// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Batched multi-window GPU wave decoding (`on_gpu_group`) with continuous slot refill,
//! live-lane compaction, and piggybacked language-detection probes. Requires a [`Batched`]
//! proof value so it can never run with the Neural Engine encoder.

use std::sync::mpsc::SyncSender;
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::Moss;
use super::arena::{
  Arena, Batched, EncArena, EncBuffers, WaveBuffers, alloc_enc_arena, ensure_prefill_x,
};
use super::config::{AHEAD, AHEAD_WIDE, Config, Ms, ahead_for};
use super::encoder::{ChunkEncoder, encode_chunks_and_adapt, is_silent_i16};
use super::guard::DecodeGuard;
use super::long::{_WaveStore, StagedWindow, WindowProfiles};
use super::plan::{Plan, Prepared, WindowOutput};
use super::probe::{ProbeJob, ProbeOutcome, WaveGuard};
use crate::Transcript;
use crate::error::Result;
use crate::gpu::{Buffer, DeviceKind, Gpu, Groups, Pass};
use crate::lanes::{
  ActiveLane, BatchPlan, LaneMask, MAX_LANES, SpeculativeLoop, active_max_pos, batch_budget,
  drive_speculative, sort_lpt, write_active_positions, write_active_tokens,
};
use crate::qwen3::lm::{Buffers as LmBuffers, Lm, PrefillLane};
use crate::transformer::rope_table;

/// Input for a `Pending` wave item: borrowed PCM (`f32` or lossless `i16`), a window staged in a
/// [`_WaveStore`], or precomputed mel frames owned by a piggybacked probe.
enum PendingInput<'a> {
  Pcm(&'a [f32]),
  Pcm16(&'a [i16]),
  Stored { offset: u64, len: usize, pcm16: bool },
  Precomputed { pcm: &'a [f32], mel: Vec<f32> },
  Mel(Vec<f32>),
}

/// Mel source retained by an `Active` lane during GPU decode. Transcription windows keep only the
/// borrowed slice or store descriptor and drop each ~960 KiB mel chunk immediately after GPU
/// upload, recomputing chunk-by-chunk at `collapse` for speaker profiles; probes retain owned mel
/// for retries.
enum ActiveMel<'a> {
  Pcm(&'a [f32]),
  Pcm16(&'a [i16]),
  Stored { offset: u64, len: usize, pcm16: bool },
  Mel(Vec<f32>),
}

/// Lifecycle of one window inside a batched GPU wave:
/// `Pending` (queued PCM slice or precomputed mel) -> `Active` (decode guard in a slot, without
/// retaining uploaded window mel frames) -> `Done` (compact speaker profiles stored).
#[allow(clippy::large_enum_variant)]
enum WindowState<'a> {
  Pending(PendingInput<'a>),
  Active {
    audio: ActiveMel<'a>,
    guard: DecodeGuard<'a>,
    out: Vec<u32>,
  },
  Done(WindowOutput),
  /// Scaled token budget filled without EOS; retry at `max_budget` after the wave exits.
  Retry,
  /// Transient placeholder while moving an owned `Mel` buffer out of `Pending` into `Active`.
  Empty,
}

/// Origin of a [`WaveItem`]: a transcription window from the caller's wave, or a piggybacked
/// language-detection probe with its reply channel (taken when the probe finishes).
enum Source {
  Window,
  Probe(Option<SyncSender<ProbeOutcome>>),
}

/// One window slot in a batched GPU wave, pairing its plan metadata with its [`WindowState`].
struct WaveItem<'a> {
  chunk_toks: Vec<usize>,
  plan: Plan,
  budget: usize,
  max_budget: usize,
  clip_ms: Ms,
  max_duration_ms: Ms,
  state: WindowState<'a>,
  source: Source,
}

impl<'a> From<Prepared<'a>> for WaveItem<'a> {
  fn from(p: Prepared<'a>) -> Self {
    Self {
      chunk_toks: p.chunk_toks,
      plan: p.plan,
      budget: p.budget,
      max_budget: p.budget,
      clip_ms: p.clip_ms,
      max_duration_ms: p.max_duration_ms,
      state: WindowState::Pending(PendingInput::Pcm(p.pcm)),
      source: Source::Window,
    }
  }
}

impl<'a> From<ProbeJob> for WaveItem<'a> {
  fn from(job: ProbeJob) -> Self {
    Self {
      chunk_toks: job.chunk_toks,
      plan: job.plan,
      budget: job.budget,
      max_budget: job.max_budget,
      clip_ms: job.clip_ms,
      max_duration_ms: job.max_duration_ms,
      state: WindowState::Pending(PendingInput::Mel(job.mel)),
      source: Source::Probe(Some(job.reply)),
    }
  }
}

/// Inserts a probe into a recycled slot in `items`, avoiding unbounded `items` growth during
/// sustained probe traffic.
fn alloc_probe_item<'a>(
  items: &mut Vec<WaveItem<'a>>,
  free_probes: &mut Vec<usize>,
  job: ProbeJob,
) -> usize {
  if let Some(wi) = free_probes.pop() {
    items[wi] = WaveItem::from(job);
    wi
  } else {
    let wi = items.len();
    items.push(WaveItem::from(job));
    wi
  }
}

impl WaveItem<'_> {
  /// Remaining generation budget for an active wave item after `after` speculative steps.
  fn remaining_budget(&self, after: usize) -> usize {
    match &self.state {
      WindowState::Active { out, .. } => self.budget.saturating_sub(out.len() + after),
      WindowState::Pending(_) | WindowState::Done(_) | WindowState::Retry | WindowState::Empty => 0,
    }
  }
}

/// One lane of a grouped prefill: its decode lane, the offset of its prompt IDs in the batch's
/// IDs buffer, its wave item, and its first stacked mel chunk in [`EncArena::enc_mels`].
#[derive(Clone, Copy)]
pub(super) struct PrefillSlot {
  lane: usize,
  ids: usize,
  item: usize,
  mel: usize,
}

/// Shared state of one grouped prefill pass: the items, their prompt IDs, the residual buffers
/// and the handles the staging reads.
struct PrefillBatch<'a, 'b> {
  cfg: &'a Config,
  lm_model: &'a Lm,
  items: &'a [WaveItem<'b>],
  ids: &'a Buffer,
  /// Extra residual buffers past `lm_x`, one per lane beyond the first.
  x: &'a [Buffer],
  adaptor_h: &'a Buffer,
  lm: &'a LmBuffers,
  lm_x: &'a Buffer,
}

impl PrefillBatch<'_, '_> {
  fn h(&self) -> usize {
    self.cfg.text.hidden
  }

  fn d(&self) -> usize {
    self.cfg.audio.d_model
  }

  fn mels(&self) -> usize {
    self.cfg.audio.mel_bins
  }

  fn mel_frames(&self) -> usize {
    self.cfg.frontend.nb_max_frames
  }

  fn src(&self) -> usize {
    self.cfg.audio.max_src_pos
  }

  fn merge(&self) -> usize {
    self.cfg.adaptor.merge_size
  }

  /// Residual buffer of the `k`-th lane prefilled in one sweep (`lm_x` holds the first).
  fn x(&self, k: usize) -> &Buffer {
    if k == 0 { self.lm_x } else { &self.x[k - 1] }
  }

  /// Stages `slot`'s prompt into `x` from the adaptor's rows: audio copies, then text spans.
  /// Returns its prefill lane (the prompt without its last token).
  fn stage<'x>(&self, pass: &mut Pass, slot: PrefillSlot, x: &'x Buffer) -> PrefillLane<'x> {
    let plan = &self.items[slot.item].plan;
    pass.copy_rows(self.adaptor_h, x, &plan.audio_copies, self.h());
    for &(ids_off, row, len) in &plan.text_spans {
      self.lm_model.record_embed_into(pass, self.lm, x, (self.ids, slot.ids + ids_off), len, row);
    }
    PrefillLane { rows: plan.prompt_len - 1, pos: 0, lane: slot.lane, x }
  }

  /// Encodes `slots`' chunks through the encoder in batched passes, runs the adaptor over each
  /// pass's audio rows, then stages and prefills its lanes in one `record_prefill` sweep. A slot
  /// with more chunks than `chunk_enc.batch_max` is skipped here and stays for `prefill_one`.
  fn prefill_with_adaptor(
    &self,
    pass: &mut Pass,
    chunk_enc: &ChunkEncoder<'_>,
    slots: &[PrefillSlot],
    copies: &mut Vec<(usize, usize, usize)>,
  ) {
    let ChunkEncoder { batch_max: batch, enc, encoder, adaptor, .. } = *chunk_enc;
    let (mels, mel_frames, d, src, merge, h) =
      (self.mels(), self.mel_frames(), self.d(), self.src(), self.merge(), self.h());
    let mut staged = Vec::with_capacity(batch.min(slots.len()));
    let mut i = 0;
    while i < slots.len() {
      let mut take = 0;
      let mut total = 0;
      while i + take < slots.len()
        && total + self.items[slots[i + take].item].chunk_toks.len() <= batch
      {
        total += self.items[slots[i + take].item].chunk_toks.len();
        take += 1;
      }
      if take == 0 {
        i += 1;
        continue;
      }
      let mut row = 0;
      for slot in &slots[i..i + take] {
        for ci in 0..self.items[slot.item].chunk_toks.len() {
          pass.copy_rows(
            &enc.enc_mels,
            &enc.enc_mel,
            &[((slot.mel + ci) * mel_frames, 0, mel_frames)],
            mels,
          );
          pass.copy_rows(&encoder.pos_buf, &enc.enc_t.y, &[(0, 0, src)], d);
          encoder.record_conv(pass, &enc.enc_mel, &enc.enc_t, &enc.enc_t.y, mels, src);
          pass.copy_rows(&enc.enc_t.y, &enc.enc_t.x, &[(0, row * src, src)], d);
          row += 1;
        }
      }
      encoder.blocks.record_batched(pass, &enc.enc_t, src, total);
      let mut y = 0;
      staged.clear();
      for (k, &slot) in slots[i..i + take].iter().enumerate() {
        let chunks = &self.items[slot.item].chunk_toks;
        copies.clear();
        let mut dst = 0;
        for &toks in chunks {
          let enc_frames = toks * merge;
          copies.push((y * src, dst, enc_frames));
          dst += enc_frames;
          y += 1;
        }
        pass.copy_rows(&enc.enc_t.y, &enc.adaptor_in, copies, d);
        let total_audio: usize = chunks.iter().sum();
        adaptor.record(pass, &enc.adaptor_in, self.adaptor_h, &enc.adaptor_out, total_audio, h);
        staged.push(self.stage(pass, slot, self.x(k)));
      }
      self.lm_model.record_prefill(pass, self.lm, &staged);
      i += take;
    }
  }
}

impl Moss {
  /// Precomputes mel frames for a queued PCM window while the CPU waits on the GPU.
  fn precompute_pending(&self, item: &mut WaveItem<'_>) {
    if !matches!(item.state, WindowState::Pending(PendingInput::Pcm(_))) {
      return;
    }
    let WindowState::Pending(PendingInput::Pcm(pcm)) =
      std::mem::replace(&mut item.state, WindowState::Empty)
    else {
      unreachable!();
    };
    let mel = self.compute_window_mel(pcm);
    item.state = WindowState::Pending(PendingInput::Precomputed { pcm, mel });
  }

  /// Transitions a `Pending` wave item to `Active` and uploads its mel frames chunk-by-chunk
  /// (at most one 30 s chunk ≈ `960 KiB` live in host RAM). Transcription windows drop the chunk
  /// immediately after upload; probes retain owned mel for retries.
  fn activate_and_upload<'a>(
    &'a self,
    item: &mut WaveItem<'a>,
    store: Option<&mut (dyn _WaveStore + '_)>,
    mut upload_chunk: impl FnMut(usize, &[f32]),
  ) -> Result<()> {
    let (mel_frames, mels, chunk_samples) =
      (self.cfg.frontend.nb_max_frames, self.cfg.audio.mel_bins, self.cfg.frontend.n_samples);
    let stride = mel_frames * mels;
    let chunks = item.chunk_toks.len();

    if matches!(item.state, WindowState::Pending(_)) {
      let audio = match std::mem::replace(&mut item.state, WindowState::Empty) {
        WindowState::Pending(PendingInput::Pcm(pcm)) => {
          let mut slot = vec![0.0f32; stride];
          for ci in 0..chunks {
            self.compute_window_mel_chunk(pcm, ci, &mut slot);
            upload_chunk(ci, &slot);
          }
          ActiveMel::Pcm(pcm)
        }
        WindowState::Pending(PendingInput::Pcm16(pcm)) => {
          let mut slot = vec![0.0f32; stride];
          for ci in 0..chunks {
            self.compute_window_mel_chunk_i16(pcm, ci, &mut slot);
            upload_chunk(ci, &slot);
          }
          ActiveMel::Pcm16(pcm)
        }
        WindowState::Pending(PendingInput::Stored { offset, len, pcm16 }) => {
          let s = store.expect("stored wave item requires a WaveStore");
          let mut slot = vec![0.0f32; stride];
          let mut chunk_i16 = Vec::new();
          let mut chunk_f32 = Vec::new();
          for ci in 0..chunks {
            let start = ci * chunk_samples;
            let count = (start + chunk_samples).min(len) - start;
            slot.fill(0.0);
            if pcm16 {
              read_stored_i16_into(s, offset, start, count, &mut chunk_i16)?;
              self.frontend.compute_i16_into(&chunk_i16, &mut slot);
            } else {
              read_stored_f32_into(s, offset, start, count, false, &mut chunk_f32)?;
              self.frontend.compute_into(&chunk_f32, &mut slot);
            }
            upload_chunk(ci, &slot);
          }
          ActiveMel::Stored { offset, len, pcm16 }
        }
        WindowState::Pending(PendingInput::Precomputed { pcm, mel }) => {
          for ci in 0..chunks {
            upload_chunk(ci, &mel[ci * stride..(ci + 1) * stride]);
          }
          drop(mel);
          ActiveMel::Pcm(pcm)
        }
        WindowState::Pending(PendingInput::Mel(mel)) => {
          for ci in 0..chunks {
            upload_chunk(ci, &mel[ci * stride..(ci + 1) * stride]);
          }
          ActiveMel::Mel(mel)
        }
        _ => unreachable!(),
      };
      let guard = DecodeGuard::new(
        &self.tok,
        self.cfg.eos_token_id,
        item.budget,
        Some(item.max_duration_ms.get()),
      );
      item.state = WindowState::Active { audio, guard, out: Vec::new() };
      return Ok(());
    }
    match &item.state {
      WindowState::Active { audio: ActiveMel::Mel(mel), .. } => {
        for ci in 0..chunks {
          upload_chunk(ci, &mel[ci * stride..(ci + 1) * stride]);
        }
      }
      WindowState::Active { audio: ActiveMel::Pcm(pcm), .. } => {
        let mut slot = vec![0.0f32; stride];
        for ci in 0..chunks {
          self.compute_window_mel_chunk(pcm, ci, &mut slot);
          upload_chunk(ci, &slot);
        }
      }
      WindowState::Active { audio: ActiveMel::Pcm16(pcm), .. } => {
        let mut slot = vec![0.0f32; stride];
        for ci in 0..chunks {
          self.compute_window_mel_chunk_i16(pcm, ci, &mut slot);
          upload_chunk(ci, &slot);
        }
      }
      WindowState::Active { audio: ActiveMel::Stored { offset, len, pcm16 }, .. } => {
        let s = store.expect("stored wave item requires a WaveStore");
        let mut slot = vec![0.0f32; stride];
        let mut chunk_i16 = Vec::new();
        let mut chunk_f32 = Vec::new();
        for ci in 0..chunks {
          let start = ci * chunk_samples;
          let count = (start + chunk_samples).min(*len) - start;
          slot.fill(0.0);
          if *pcm16 {
            read_stored_i16_into(s, *offset, start, count, &mut chunk_i16)?;
            self.frontend.compute_i16_into(&chunk_i16, &mut slot);
          } else {
            read_stored_f32_into(s, *offset, start, count, false, &mut chunk_f32)?;
            self.frontend.compute_into(&chunk_f32, &mut slot);
          }
          upload_chunk(ci, &slot);
        }
      }
      WindowState::Done(_) | WindowState::Retry => {
        unreachable!("finished wave item re-entered a GPU slot")
      }
      WindowState::Pending(_) | WindowState::Empty => unreachable!(),
    }
    Ok(())
  }

  /// Finishes a window from `ActiveMel`, computing speaker mel profiles chunk-by-chunk (at most
  /// one 30 s mel chunk ≈ `960 KiB` live) so full multi-chunk mel buffers are never retained.
  fn finish_active_window(
    &self,
    clip_ms: Ms,
    max_duration_ms: Ms,
    ids: &[u32],
    chunks: usize,
    audio: &ActiveMel<'_>,
    store: Option<&mut (dyn _WaveStore + '_)>,
  ) -> WindowOutput {
    let (mel_frames, mels, chunk_samples) =
      (self.cfg.frontend.nb_max_frames, self.cfg.audio.mel_bins, self.cfg.frontend.n_samples);
    let (raw, segments) = self.window_text(clip_ms, max_duration_ms, ids);
    let profiles = match audio {
      ActiveMel::Mel(mel) => WindowProfiles::compute(&segments, mel, mel_frames, mels),
      ActiveMel::Pcm(pcm) => {
        WindowProfiles::compute_chunked(&segments, chunks, mel_frames, mels, |ci, slot| {
          self.compute_window_mel_chunk(pcm, ci, slot);
        })
      }
      ActiveMel::Pcm16(pcm) => {
        WindowProfiles::compute_chunked(&segments, chunks, mel_frames, mels, |ci, slot| {
          self.compute_window_mel_chunk_i16(pcm, ci, slot);
        })
      }
      ActiveMel::Stored { offset, len, pcm16 } => match store {
        Some(s) => {
          let mut chunk_i16 = Vec::new();
          let mut chunk_f32 = Vec::new();
          WindowProfiles::compute_chunked(&segments, chunks, mel_frames, mels, |ci, slot| {
            let start = ci * chunk_samples;
            let count = (start + chunk_samples).min(*len) - start;
            slot.fill(0.0);
            if *pcm16 {
              if read_stored_i16_into(s, *offset, start, count, &mut chunk_i16).is_ok() {
                self.frontend.compute_i16_into(&chunk_i16, slot);
              }
            } else if read_stored_f32_into(s, *offset, start, count, false, &mut chunk_f32).is_ok()
            {
              self.frontend.compute_into(&chunk_f32, slot);
            }
          })
        }
        None => WindowProfiles::empty(mels),
      },
    };
    (raw, segments, profiles)
  }

  /// Collapses an `Active` wave item into `Done(WindowOutput)`, freeing its decode state
  /// immediately. Piggybacked probes send their transcript (or retry request on scaled budget
  /// exhaustion) straight to their reply channel. Returns `true` when a probe slot was collapsed
  /// so the wave can recycle its entry.
  fn collapse(&self, item: &mut WaveItem<'_>, store: Option<&mut (dyn _WaveStore + '_)>) -> bool {
    if let Source::Probe(reply) = &mut item.source {
      if let Some(tx) = reply.take() {
        let retry_mel = match &mut item.state {
          WindowState::Active { audio: ActiveMel::Mel(mel), guard, out }
            if guard.should_retry(out.len(), item.max_budget) =>
          {
            Some(std::mem::take(mel))
          }
          _ => None,
        };
        if let Some(mel) = retry_mel {
          let _ = tx.send(ProbeOutcome::RetryFullBudget(mel));
          item.state = WindowState::Done(self.empty_output());
          return true;
        }
        let transcript = match &item.state {
          WindowState::Active { out, .. } => {
            let (raw, segments) = self.window_text(item.clip_ms, item.max_duration_ms, out);
            self.transcript_from_window(raw, segments, item.clip_ms, None)
          }
          WindowState::Pending(_)
          | WindowState::Done(_)
          | WindowState::Retry
          | WindowState::Empty => Transcript::default(),
        };
        let _ = tx.send(ProbeOutcome::Done(Ok(transcript)));
      }
      item.state = WindowState::Done(self.empty_output());
      return true;
    }
    let output = match &item.state {
      WindowState::Active { guard, out, .. } if guard.should_retry(out.len(), item.max_budget) => {
        // Retry at `max_budget` via the single-window path once the wave finishes, keeping batched
        // and singleton decode semantics identical.
        item.state = WindowState::Retry;
        return false;
      }
      WindowState::Active { audio, out, .. } => self.finish_active_window(
        item.clip_ms,
        item.max_duration_ms,
        out,
        item.chunk_toks.len(),
        audio,
        store,
      ),
      WindowState::Pending(_) | WindowState::Empty => self.empty_output(),
      WindowState::Done(_) | WindowState::Retry => return false,
    };
    item.state = WindowState::Done(output);
    false
  }

  /// Consumes a probe wave item's decode state into its [`Transcript`].
  fn finish_probe(&self, state: WindowState<'_>, clip_ms: Ms, max_duration_ms: Ms) -> Transcript {
    match state {
      WindowState::Active { out, .. } => {
        let (raw, segments) = self.window_text(clip_ms, max_duration_ms, &out);
        self.transcript_from_window(raw, segments, clip_ms, None)
      }
      WindowState::Pending(_) | WindowState::Done(_) | WindowState::Retry | WindowState::Empty => {
        Transcript::default()
      }
    }
  }

  /// Consumes a wave item into its [`WindowOutput`], collapsing it if still active.
  fn finish_item(
    &self,
    item: WaveItem<'_>,
    store: Option<&mut (dyn _WaveStore + '_)>,
  ) -> WindowOutput {
    let chunks = item.chunk_toks.len();
    match item.state {
      WindowState::Done(output) => output,
      WindowState::Active { audio, out, .. } => {
        self.finish_active_window(item.clip_ms, item.max_duration_ms, &out, chunks, &audio, store)
      }
      WindowState::Pending(_) | WindowState::Retry | WindowState::Empty => self.empty_output(),
    }
  }

  /// Acquires `arena` without bypassing a drained incompatible probe's direct handoff ticket,
  /// rechecking `waiting_direct` after locking and releasing `arena` if a ticket arrived while
  /// waiting.
  fn lock_arena_fair<'a>(&self, arena: &'a Mutex<Option<Arena>>) -> MutexGuard<'a, Option<Arena>> {
    loop {
      self.probes.wait_turn();
      let guard = arena.lock().unwrap_or_else(PoisonError::into_inner);
      if !self.probes.has_waiting_direct() {
        return guard;
      }
      drop(guard);
    }
  }

  /// Activates each slot's item mel and stacks it into `enc_mels` chunk-by-chunk.
  fn stage_mels<'a>(
    &'a self,
    gpu: &Gpu,
    enc: &EncArena,
    items: &mut [WaveItem<'a>],
    slots: &[PrefillSlot],
    mut store: Option<&mut (dyn _WaveStore + '_)>,
  ) -> Result<()> {
    let stride = self.cfg.frontend.nb_max_frames * self.cfg.audio.mel_bins;
    for slot in slots {
      let s = store.as_deref_mut();
      self.activate_and_upload(&mut items[slot.item], s, |ci, chunk| {
        gpu.write_at(&enc.enc_mels, (slot.mel + ci) * stride, chunk);
      })?;
    }
    Ok(())
  }

  /// Runs inference on several windows together, in order, returning each window's
  /// `(raw_text, parsed_segments, mel_profiles)`. Only the GPU backend batches, and only the LM
  /// decode: the encoder already runs its chunks in one pass, and each window keeps its own KV
  /// cache, positions and stopping point.
  pub(super) fn infer_windows(
    &self,
    windows: &[&[f32]],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<Vec<WindowOutput>> {
    let mut out = Vec::with_capacity(windows.len());
    let suffix = self.prompt_suffix(language, hotwords);
    let Some(batched) = self.batched() else {
      for w in windows {
        let Some(prep) = self.prepare_with_suffix(w, &suffix)? else {
          out.push(self.empty_output());
          continue;
        };
        let decoded = self.decode_prepared(prep)?;
        out.push(self.finish_window(
          decoded.clip_ms,
          decoded.max_duration_ms,
          &decoded.out,
          &decoded.mel,
        ));
      }
      return Ok(out);
    };
    const MAX_WAVE: usize = 64;
    let mut i = 0;
    while i < windows.len() {
      let mut group: Vec<Prepared<'_>> = Vec::new();
      let mut j = i;
      let mut silent = false;
      while j < windows.len() && group.len() < MAX_WAVE {
        let Some(prep) = self.prepare_with_suffix(windows[j], &suffix)? else {
          silent = true;
          break;
        };
        group.push(prep);
        j += 1;
      }
      if group.is_empty() {
        out.push(self.empty_output());
        i += 1;
        continue;
      }
      if group.len() == 1 {
        if let Some(prep) = group.pop() {
          let decoded = self.decode_prepared(prep)?;
          out.push(self.finish_window(
            decoded.clip_ms,
            decoded.max_duration_ms,
            &decoded.out,
            &decoded.mel,
          ));
        }
      } else {
        out.extend(self.on_gpu_group(batched, group)?);
      }
      if silent {
        out.push(self.empty_output());
        i = j + 1;
      } else {
        i = j;
      }
    }
    Ok(out)
  }

  /// Lossless PCM16 variant of [`Self::infer_windows`]: never expands the whole wave to `f32`.
  pub(super) fn infer_windows_i16(
    &self,
    windows: &[&[i16]],
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<Vec<WindowOutput>> {
    let mut out = Vec::with_capacity(windows.len());
    let suffix = self.prompt_suffix(language, hotwords);
    let Some(batched) = self.batched() else {
      for w in windows {
        if w.len() < crate::whisper::frontend::HOP || is_silent_i16(w) {
          out.push(self.empty_output());
          continue;
        }
        let pcm_f32: Vec<f32> = w.iter().map(|&s| f32::from(s) / 32768.0).collect();
        let Some(prep) = self.prepare_len_with_suffix(&pcm_f32, pcm_f32.len(), &suffix)? else {
          out.push(self.empty_output());
          continue;
        };
        let decoded = self.decode_prepared(prep)?;
        out.push(self.finish_window(
          decoded.clip_ms,
          decoded.max_duration_ms,
          &decoded.out,
          &decoded.mel,
        ));
      }
      return Ok(out);
    };
    let mut group_items: Vec<(WaveItem<'_>, PendingInput<'_>)> = Vec::new();
    let mut silent_flags: Vec<bool> = Vec::with_capacity(windows.len());
    for w in windows {
      if w.len() < crate::whisper::frontend::HOP || is_silent_i16(w) {
        silent_flags.push(true);
        continue;
      }
      let Some(prep) = self.prepare_len_with_suffix(&[], w.len(), &suffix)? else {
        silent_flags.push(true);
        continue;
      };
      let max_budget =
        (self.cfg.default_max_new_tokens as usize).min(self.max_ctx - prep.plan.prompt_len);
      let item = WaveItem {
        chunk_toks: prep.chunk_toks,
        plan: prep.plan,
        budget: prep.budget,
        max_budget,
        clip_ms: prep.clip_ms,
        max_duration_ms: prep.max_duration_ms,
        state: WindowState::Pending(PendingInput::Pcm16(w)),
        source: Source::Window,
      };
      group_items.push((item, PendingInput::Pcm16(w)));
      silent_flags.push(false);
    }
    let mut results = if group_items.is_empty() {
      Vec::new()
    } else if group_items.len() == 1 {
      let (item, src) = group_items.pop().unwrap();
      let PendingInput::Pcm16(w) = src else { unreachable!() };
      let pcm_f32: Vec<f32> = w.iter().map(|&s| f32::from(s) / 32768.0).collect();
      let cols = (item.plan.prompt_len + item.budget).next_multiple_of(256).min(self.max_ctx);
      let prep = Prepared {
        pcm: &pcm_f32,
        chunk_toks: item.chunk_toks,
        plan: item.plan,
        budget: item.budget,
        cols,
        clip_ms: item.clip_ms,
        max_duration_ms: item.max_duration_ms,
      };
      let decoded = self.decode_prepared(prep)?;
      vec![self.finish_window(decoded.clip_ms, decoded.max_duration_ms, &decoded.out, &decoded.mel)]
    } else {
      let (items, retries): (Vec<_>, Vec<_>) = group_items.into_iter().unzip();
      self.on_gpu_items(batched, items, retries, None)?
    }
    .into_iter();
    for silent in silent_flags {
      out.push(if silent { self.empty_output() } else { results.next().unwrap() });
    }
    Ok(out)
  }

  /// Runs inference on windows already written to `store`, reading at most one window/chunk into
  /// host RAM at a time while keeping all GPU lanes filled.
  pub(super) fn infer_windows_stored(
    &self,
    staged: &[StagedWindow],
    store: &mut dyn _WaveStore,
    language: Option<&str>,
    hotwords: &[String],
  ) -> Result<Vec<WindowOutput>> {
    let mut out = Vec::with_capacity(staged.len());
    let suffix = self.prompt_suffix(language, hotwords);
    let Some(batched) = self.batched() else {
      for win in staged {
        if win.silent {
          out.push(self.empty_output());
          continue;
        }
        let pcm_f32 = read_stored_f32(store, win.offset, win.len, win.pcm16)?;
        let Some(prep) = self.prepare_len_with_suffix(&pcm_f32, pcm_f32.len(), &suffix)? else {
          out.push(self.empty_output());
          continue;
        };
        let decoded = self.decode_prepared(prep)?;
        out.push(self.finish_window(
          decoded.clip_ms,
          decoded.max_duration_ms,
          &decoded.out,
          &decoded.mel,
        ));
      }
      return Ok(out);
    };
    let mut items = Vec::new();
    let mut retries = Vec::new();
    let mut silent_flags = Vec::with_capacity(staged.len());
    for win in staged {
      if win.silent {
        silent_flags.push(true);
        continue;
      }
      let Some(prep) = self.prepare_len_with_suffix(&[], win.len, &suffix)? else {
        silent_flags.push(true);
        continue;
      };
      let max_budget =
        (self.cfg.default_max_new_tokens as usize).min(self.max_ctx - prep.plan.prompt_len);
      items.push(WaveItem {
        chunk_toks: prep.chunk_toks,
        plan: prep.plan,
        budget: prep.budget,
        max_budget,
        clip_ms: prep.clip_ms,
        max_duration_ms: prep.max_duration_ms,
        state: WindowState::Pending(PendingInput::Stored {
          offset: win.offset,
          len: win.len,
          pcm16: win.pcm16,
        }),
        source: Source::Window,
      });
      retries.push(PendingInput::Stored { offset: win.offset, len: win.len, pcm16: win.pcm16 });
      silent_flags.push(false);
    }
    let mut results = if items.is_empty() {
      Vec::new()
    } else if items.len() == 1 {
      let item = items.pop().unwrap();
      let PendingInput::Stored { offset, len, pcm16 } = retries.pop().unwrap() else {
        unreachable!()
      };
      let pcm_f32 = read_stored_f32(store, offset, len, pcm16)?;
      let cols = (item.plan.prompt_len + item.budget).next_multiple_of(256).min(self.max_ctx);
      let prep = Prepared {
        pcm: &pcm_f32,
        chunk_toks: item.chunk_toks,
        plan: item.plan,
        budget: item.budget,
        cols,
        clip_ms: item.clip_ms,
        max_duration_ms: item.max_duration_ms,
      };
      let decoded = self.decode_prepared(prep)?;
      vec![self.finish_window(decoded.clip_ms, decoded.max_duration_ms, &decoded.out, &decoded.mel)]
    } else {
      self.on_gpu_items(batched, items, retries, Some(store))?
    }
    .into_iter();
    for silent in silent_flags {
      out.push(if silent { self.empty_output() } else { results.next().unwrap() });
    }
    Ok(out)
  }

  /// Decodes `group` continuously across up to [`MAX_LANES`](super::config::MAX_LANES) GPU slots
  /// (`self.lanes_for(cap)`): each lane keeps its own KV cache and stopping guard, and whenever a
  /// lane finishes while more windows remain in `group`, the next queued window is prefilled into
  /// that exact free slot so all slots stay busy across the wave. Mel frames are computed lazily
  /// on lane entry and dropped into compact speaker profiles as soon as each lane finishes. The
  /// stitcher still runs on the results in order in [`long`](super::long).
  pub(super) fn on_gpu_group<'a>(
    &'a self,
    batched: Batched<'a>,
    group: Vec<Prepared<'a>>,
  ) -> Result<Vec<WindowOutput>> {
    let mut retries = Vec::with_capacity(group.len());
    let mut items = Vec::with_capacity(group.len());
    for p in group {
      retries.push(PendingInput::Pcm(p.pcm));
      let max_budget =
        (self.cfg.default_max_new_tokens as usize).min(self.max_ctx - p.plan.prompt_len);
      let mut item = WaveItem::from(p);
      item.max_budget = max_budget;
      items.push(item);
    }
    self.on_gpu_items(batched, items, retries, None)
  }

  fn on_gpu_items<'a>(
    &'a self,
    batched: Batched<'a>,
    mut items: Vec<WaveItem<'a>>,
    retries: Vec<PendingInput<'a>>,
    mut store: Option<&mut (dyn _WaveStore + '_)>,
  ) -> Result<Vec<WindowOutput>> {
    let gpu = batched.gpu;
    let group_len = items.len();
    let order = sort_lpt(group_len, |i| items[i].plan.prompt_len);
    let group_cols: Vec<usize> = items
      .iter()
      .map(|w| (w.plan.prompt_len + w.budget).next_multiple_of(256).min(self.max_ctx))
      .collect();
    let h = self.cfg.text.hidden;
    let hd = self.cfg.audio.d_model / self.cfg.audio.heads;
    let mut free_probes: Vec<usize> = Vec::new();
    let mut next_order = 0usize;
    let mut consecutive_probes = 0usize;

    while next_order < order.len() {
      let rem = &order[next_order..];
      let cap = rem.iter().map(|&wi| group_cols[wi]).max().unwrap();
      let lanes = rem.len().min(self.lanes_for(cap));
      let rem_init = &rem[..lanes];
      let ids_len = lanes * cap;
      let max_prefill = rem.iter().map(|&wi| items[wi].plan.prompt_len - 1).max().unwrap();
      let init_chunks: usize = rem_init.iter().map(|&wi| items[wi].chunk_toks.len()).sum();
      let max_single_chunks: usize =
        rem.iter().map(|&wi| items[wi].chunk_toks.len()).max().unwrap();
      let total_chunks = init_chunks.max(max_single_chunks);
      let max_audio =
        rem.iter().map(|&wi| items[wi].chunk_toks.iter().sum::<usize>()).max().unwrap();

      let mut guard = self.lock_arena_fair(batched.arena);
      let a = match guard.take() {
        Some(a)
          if a.enc.gpu().is_some_and(|e| e.enc_chunks >= total_chunks)
            && a.max_audio >= max_audio
            && a.lm.rows >= max_prefill
            && a.lm.cols >= cap
            && a.lm.lanes >= lanes
            && a.lm.is_q8()
            && a.ids_len >= ids_len =>
        {
          guard.insert(a)
        }
        old => {
          let fit = |n: usize, prev: Option<usize>| n.max(prev.unwrap_or(0));
          let enc_chunks = fit(total_chunks, old.as_ref().and_then(|a| a.enc.enc_chunks()));
          let max_audio = fit(max_audio, old.as_ref().map(|a| a.max_audio));
          let rows = fit(max_prefill, old.as_ref().map(|a| a.lm.rows));
          // Shrink `cols` after a much wider prior request so high-water latching doesn't starve
          // concurrent batch size on later shorter windows or overshoot the KV budget.
          let prev_cols = old
            .as_ref()
            .map(|a| a.lm.cols)
            .filter(|&pc| pc <= cap.saturating_mul(2) && self.lanes_for(pc) >= lanes);
          let cols = fit(cap, prev_cols).min(self.max_ctx);
          let lanes =
            fit(lanes, old.as_ref().map(|a| a.lm.lanes)).min(self.lanes_for(cols)).max(lanes);
          let ids_len = fit(ids_len, old.as_ref().map(|a| a.ids_len));
          drop(old);

          let audio_rows = max_audio.next_multiple_of(64);
          let enc =
            EncBuffers::Gpu(Box::new(alloc_enc_arena(gpu, &self.cfg, enc_chunks, audio_rows)));
          let table = rope_table(self.cfg.text.rope_theta, self.cfg.text.head_dim, cols);
          guard.insert(Arena {
            enc,
            adaptor_h: gpu.buffer(audio_rows * h),
            max_audio,
            lm: batched.lm.batch_buffers_q8(gpu, rows, cols, lanes, &table),
            single: None,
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

      let EncBuffers::Gpu(enc) = &a.enc else {
        unreachable!("Batched wave arenas always allocate GPU encoder buffers");
      };
      let max_enc_chunks = enc.enc_chunks;
      let max_audio_cap = a.max_audio;
      let max_rows_cap = a.lm.rows;
      let _wave = WaveGuard::enter(&self.probes);

      // Drain waiting probes into initial lanes without overrunning `enc_chunks` for remaining
      // original slots and without letting sustained probe traffic starve transcription windows.
      let mut init_slots: Vec<usize> = Vec::with_capacity(lanes);
      let mut rem_chunks = max_enc_chunks;
      let mut drain_for_probe =
        self.probes.has_incompatible(max_enc_chunks, max_audio_cap, max_rows_cap, cap);
      let mut tail_probes = 0usize;
      for l in 0..lanes {
        let orig_tail: usize = order[next_order..next_order + (lanes - 1 - l)]
          .iter()
          .map(|&wi| items[wi].chunk_toks.len())
          .sum();
        let probe_chunks_cap = rem_chunks.saturating_sub(orig_tail);
        let allow_probe = consecutive_probes == 0 || next_order >= order.len();
        let picked = if allow_probe {
          self.probes.pop_fitting(probe_chunks_cap, max_audio_cap, max_rows_cap, cap)
        } else {
          None
        };
        if let Some(job) = picked {
          rem_chunks -= job.chunk_toks.len();
          let wi = alloc_probe_item(&mut items, &mut free_probes, job);
          init_slots.push(wi);
          consecutive_probes += 1;
        } else {
          let wi = order[next_order];
          rem_chunks -= items[wi].chunk_toks.len();
          init_slots.push(wi);
          next_order += 1;
          consecutive_probes = 0;
        }
      }
      let init = init_slots.as_slice();

      let mut wave_bufs = match a.wave_out.take() {
        Some(wb) if wb.lanes_cap >= lanes => wb,
        old => {
          let (ids_bits, copies, prefill_slots) =
            old.map(|wb| (wb.ids_bits, wb.copies, wb.prefill_slots)).unwrap_or_default();
          WaveBuffers {
            out_bufs: [gpu.buffer((AHEAD_WIDE + 1) * lanes), gpu.buffer((AHEAD_WIDE + 1) * lanes)],
            pos_bufs: [gpu.buffer(lanes), gpu.buffer(lanes)],
            read_fast: gpu.readback((AHEAD_WIDE + 1) * lanes),
            lanes_cap: lanes,
            ids_bits,
            copies,
            prefill_slots,
          }
        }
      };

      // Each initial lane's prompt, lane-major, with room for its generated tokens after it.
      wave_bufs.ids_bits.clear();
      wave_bufs.ids_bits.resize(ids_len, 0.0);
      for (lane, &wi) in init.iter().enumerate() {
        for (j, &id) in items[wi].plan.text_ids.iter().enumerate() {
          wave_bufs.ids_bits[lane * cap + j] = f32::from_bits(id);
        }
      }
      gpu.write(&a.ids, &wave_bufs.ids_bits);

      // Encoder, adaptor and prompt prefill of each initial lane into its own cache. With batched
      // attention, the encoder chunks of the lanes that fit one pass of the weights batch into it,
      // then each lane's adaptor and prompt prefill follow in order; a lane with more chunks runs
      // alone, batching within itself.
      let batch_max = if gpu.supports_batched_attention(hd) { 4 } else { 1 };
      let small: Vec<bool> =
        init.iter().map(|&wi| items[wi].chunk_toks.len() <= batch_max).collect();
      let grouped = batch_max > 1 && lanes > 1 && small.iter().any(|&s| s);
      let mut wave_groups = std::mem::take(&mut a.wave_groups);
      let mut prefill_x = std::mem::take(&mut a.prefill_x);
      let prefill_ctx = WavePrefill {
        moss: self,
        batched,
        enc,
        lm: &a.lm,
        ids: &a.ids,
        read: &a.read,
        adaptor_h: &a.adaptor_h,
        batch_max,
      };
      if grouped {
        let lane_items =
          init.iter().enumerate().filter(|&(lane, _)| small[lane]).map(|(lane, &wi)| (lane, wi));
        prefill_ctx.prefill_group(
          GroupScratch {
            groups: &mut wave_groups,
            prefill_x: &mut prefill_x,
            slots: &mut wave_bufs.prefill_slots,
            copies: &mut wave_bufs.copies,
          },
          &mut items,
          lane_items,
          cap,
          h,
          store.as_deref_mut(),
        )?;
      }
      for (lane, &wi) in init.iter().enumerate() {
        if grouped && small[lane] {
          continue;
        }
        prefill_ctx.prefill_one(
          &mut wave_groups,
          &mut items[wi],
          lane,
          &a.ids,
          lane * cap,
          store.as_deref_mut(),
        )?;
      }

      // Steps for all active slots using contiguous `qwen3_batch.wgsl` kernels (GQA-paired
      // attention, fused Q/K norm + RoPE + pack, 2-stage batched argmax, compact readback),
      // live-lane compaction (finished lanes consume zero projection/attention work), shared
      // bind-group cache, and continuous slot refill as queued windows become ready.
      let mut slots: Vec<Option<ActiveLane>> = vec![None; lanes];
      let mut slot_ids: Option<Buffer> = (items.len() > lanes).then(|| gpu.buffer(cap));
      for (lane, &wi) in init.iter().enumerate() {
        if items[wi].budget > 0 {
          slots[lane] = Some(ActiveLane {
            item: wi,
            cur_tok: *items[wi].plan.text_ids.last().unwrap(),
            pos: items[wi].plan.prompt_len - 1,
            limit: items[wi].budget,
          });
        } else if self.collapse(&mut items[wi], store.as_deref_mut()) {
          free_probes.push(wi);
        }
      }
      let wave_cap = wave_bufs.lanes_cap;
      let discrete = gpu.info().kind == DeviceKind::DiscreteGpu;
      let mut wave_loop = MossWaveLoop {
        prefill: prefill_ctx,
        ids_len,
        cap,
        h,
        lanes,
        max_enc_chunks,
        max_audio_cap,
        max_rows_cap,
        discrete,
        store: store.as_deref_mut(),
        items: &mut items,
        free_probes: &mut free_probes,
        order: &order,
        next_order: &mut next_order,
        drain_for_probe: &mut drain_for_probe,
        consecutive_probes: &mut consecutive_probes,
        tail_probes: &mut tail_probes,
        wave_groups: &mut wave_groups,
        prefill_x: &mut prefill_x,
        slot_ids: &mut slot_ids,
        slots,
        out_bufs: wave_bufs.out_bufs,
        pos_bufs: wave_bufs.pos_bufs,
        read_fast: wave_bufs.read_fast,
        ids_bits: wave_bufs.ids_bits,
        copies: wave_bufs.copies,
        prefill_slots: wave_bufs.prefill_slots,
        tok_bits: vec![0.0f32; lanes],
        pos_bits: vec![0.0f32; lanes],
      };
      drive_speculative(&mut wave_loop, |rec, meanwhile| gpu.finish(rec, meanwhile))?;
      a.wave_out = Some(WaveBuffers {
        out_bufs: wave_loop.out_bufs,
        pos_bufs: wave_loop.pos_bufs,
        read_fast: wave_loop.read_fast,
        lanes_cap: wave_cap,
        ids_bits: wave_loop.ids_bits,
        copies: wave_loop.copies,
        prefill_slots: wave_loop.prefill_slots,
      });
      a.wave_groups = wave_groups;
      a.prefill_x = prefill_x;
      drop(_wave);
      drop(guard);
    }
    let mut out = Vec::with_capacity(group_len);
    for (idx, item) in items.into_iter().enumerate() {
      match item.source {
        Source::Window => {
          if matches!(item.state, WindowState::Retry) {
            let budget = item.max_budget;
            let cols = (item.plan.prompt_len + budget).next_multiple_of(256).min(self.max_ctx);
            let owned_f32: Option<Vec<f32>> = match &retries[idx] {
              PendingInput::Pcm(_) => None,
              PendingInput::Pcm16(w) => Some(w.iter().map(|&s| f32::from(s) / 32768.0).collect()),
              PendingInput::Stored { offset, len, pcm16 } => {
                let s = store.as_deref_mut().expect("stored retry requires WaveStore");
                Some(read_stored_f32(s, *offset, *len, *pcm16)?)
              }
              PendingInput::Precomputed { .. } | PendingInput::Mel(_) => None,
            };
            let pcm_slice: &[f32] = match (&retries[idx], owned_f32.as_deref()) {
              (PendingInput::Pcm(p), _) => p,
              (_, Some(v)) => v,
              _ => unreachable!(),
            };
            let prep = Prepared {
              pcm: pcm_slice,
              chunk_toks: item.chunk_toks,
              plan: item.plan,
              budget,
              cols,
              clip_ms: item.clip_ms,
              max_duration_ms: item.max_duration_ms,
            };
            let mel = self.compute_window_mel(prep.pcm);
            let guard = self.lock_arena_fair(batched.arena);
            let decoded = self.decode_prepared_on_gpu(batched, guard, prep, mel)?;
            out.push(self.finish_window(
              decoded.clip_ms,
              decoded.max_duration_ms,
              &decoded.out,
              &decoded.mel,
            ));
          } else {
            out.push(self.finish_item(item, store.as_deref_mut()));
          }
        }
        Source::Probe(Some(tx)) => {
          let tr = self.finish_probe(item.state, item.clip_ms, item.max_duration_ms);
          let _ = tx.send(ProbeOutcome::Done(Ok(tr)));
        }
        Source::Probe(None) => {}
      }
    }
    Ok(out)
  }
}

#[derive(Clone, Copy)]
struct WavePrefill<'a, 'b> {
  moss: &'a Moss,
  batched: Batched<'a>,
  enc: &'b EncArena,
  lm: &'b LmBuffers,
  ids: &'b Buffer,
  read: &'b Buffer,
  adaptor_h: &'b Buffer,
  batch_max: usize,
}

/// Reads `count` raw PCM16 samples starting at sample index `start` inside a stored window.
fn read_stored_i16_into(
  store: &mut dyn _WaveStore,
  offset: u64,
  start: usize,
  count: usize,
  out: &mut Vec<i16>,
) -> Result<()> {
  out.resize(count, 0);
  store.read_at(offset + (start * 2) as u64, bytemuck::cast_slice_mut(out))
}

/// Reads `count` samples starting at sample index `start` inside a stored window into `out`,
/// using a small stack buffer for PCM16 so no second ~938 KiB heap buffer sits beside `out`.
fn read_stored_f32_into(
  store: &mut dyn _WaveStore,
  offset: u64,
  start: usize,
  count: usize,
  pcm16: bool,
  out: &mut Vec<f32>,
) -> Result<()> {
  if pcm16 {
    let mut stack = [0i16; 4096];
    out.clear();
    out.reserve(count);
    let mut done = 0usize;
    while done < count {
      let n = (count - done).min(stack.len());
      store
        .read_at(offset + ((start + done) * 2) as u64, bytemuck::cast_slice_mut(&mut stack[..n]))?;
      out.extend(stack[..n].iter().map(|&v| f32::from(v) / 32768.0));
      done += n;
    }
    Ok(())
  } else {
    out.resize(count, 0.0);
    store.read_at(offset + (start * 4) as u64, bytemuck::cast_slice_mut(out))
  }
}

fn read_stored_f32(
  store: &mut dyn _WaveStore,
  offset: u64,
  len: usize,
  pcm16: bool,
) -> Result<Vec<f32>> {
  let mut out = Vec::with_capacity(len);
  read_stored_f32_into(store, offset, 0, len, pcm16, &mut out)?;
  Ok(out)
}

struct GroupScratch<'a> {
  groups: &'a mut Groups,
  prefill_x: &'a mut Vec<Buffer>,
  slots: &'a mut Vec<PrefillSlot>,
  copies: &'a mut Vec<(usize, usize, usize)>,
}

impl<'a> WavePrefill<'a, '_> {
  fn chunk_encoder(&self) -> ChunkEncoder<'_> {
    ChunkEncoder {
      cfg: &self.moss.cfg,
      batch_max: self.batch_max,
      enc: self.enc,
      encoder: self.batched.encoder,
      adaptor: self.batched.adaptor,
    }
  }

  #[allow(clippy::too_many_arguments)]
  fn prefill_group(
    &self,
    scratch: GroupScratch<'_>,
    items: &mut [WaveItem<'a>],
    lane_items: impl IntoIterator<Item = (usize, usize)>,
    cap: usize,
    h: usize,
    store: Option<&mut (dyn _WaveStore + '_)>,
  ) -> Result<()> {
    let GroupScratch { groups, prefill_x, slots, copies } = scratch;
    slots.clear();
    let mut mel = 0;
    for (lane, wi) in lane_items {
      slots.push(PrefillSlot { lane, ids: lane * cap, item: wi, mel });
      mel += items[wi].chunk_toks.len();
    }
    if slots.is_empty() {
      return Ok(());
    }
    let gpu = self.batched.gpu;
    // Slot 0 always uses `lm.x`.
    let need_x = self.batch_max.saturating_sub(1);
    ensure_prefill_x(prefill_x, gpu, self.lm.rows, h, need_x);
    self.moss.stage_mels(gpu, self.enc, items, slots, store)?;
    let batch = PrefillBatch {
      cfg: &self.moss.cfg,
      lm_model: self.batched.lm,
      items,
      ids: self.ids,
      x: prefill_x,
      adaptor_h: self.adaptor_h,
      lm: self.lm,
      lm_x: &self.lm.x,
    };
    let chunk_enc = self.chunk_encoder();
    gpu.run(groups, self.ids, self.read, 1, |pass| {
      batch.prefill_with_adaptor(pass, &chunk_enc, slots, copies)
    })?;
    Ok(())
  }

  fn prefill_one(
    &self,
    groups: &mut Groups,
    w: &mut WaveItem<'a>,
    lane: usize,
    id_src: &Buffer,
    id_base: usize,
    store: Option<&mut (dyn _WaveStore + '_)>,
  ) -> Result<()> {
    let stride = self.moss.cfg.frontend.nb_max_frames * self.moss.cfg.audio.mel_bins;
    self.moss.activate_and_upload(w, store, |ci, chunk| {
      self.batched.gpu.write_at(&self.enc.enc_mels, ci * stride, chunk);
    })?;
    let w: &WaveItem<'a> = w;
    let chunk_enc = self.chunk_encoder();
    self.batched.gpu.run(groups, self.ids, self.read, 1, |pass| {
      encode_chunks_and_adapt(pass, &chunk_enc, &w.chunk_toks, self.adaptor_h);
      let batch = PrefillBatch {
        cfg: &self.moss.cfg,
        lm_model: self.batched.lm,
        items: std::slice::from_ref(w),
        ids: id_src,
        x: &[],
        adaptor_h: self.adaptor_h,
        lm: self.lm,
        lm_x: &self.lm.x,
      };
      let slot = PrefillSlot { lane, ids: id_base, item: 0, mel: 0 };
      let prefill = batch.stage(pass, slot, &self.lm.x).rows;
      self.batched.lm.record_rows_at(pass, self.lm, prefill, 0, lane);
    })?;
    Ok(())
  }
}

struct MossWaveLoop<'a, 'b, 'c, 'd> {
  prefill: WavePrefill<'a, 'b>,
  ids_len: usize,
  cap: usize,
  h: usize,
  lanes: usize,
  max_enc_chunks: usize,
  max_audio_cap: usize,
  max_rows_cap: usize,
  discrete: bool,
  store: Option<&'c mut (dyn _WaveStore + 'd)>,
  items: &'c mut Vec<WaveItem<'a>>,
  free_probes: &'c mut Vec<usize>,
  order: &'c [usize],
  next_order: &'c mut usize,
  drain_for_probe: &'c mut bool,
  consecutive_probes: &'c mut usize,
  tail_probes: &'c mut usize,
  wave_groups: &'c mut Groups,
  prefill_x: &'c mut Vec<Buffer>,
  slot_ids: &'c mut Option<Buffer>,
  slots: Vec<Option<ActiveLane>>,
  out_bufs: [Buffer; 2],
  pos_bufs: [Buffer; 2],
  read_fast: Buffer,
  ids_bits: Vec<f32>,
  copies: Vec<(usize, usize, usize)>,
  prefill_slots: Vec<PrefillSlot>,
  tok_bits: Vec<f32>,
  pos_bits: Vec<f32>,
}

impl MossWaveLoop<'_, '_, '_, '_> {
  fn record_steps(
    lm_model: &Lm,
    lm_bufs: &LmBuffers,
    lanes: usize,
    pass: &mut Pass,
    plan: BatchPlan,
    out: &Buffer,
    pos: &Buffer,
  ) {
    let mut active_lanes = [0usize; MAX_LANES];
    let na = plan.mask.write_lanes(&mut active_lanes);
    let compact = plan.mask.compact_mask();
    let phys = plan.mask.physical_mask();
    let vocab = lm_model.vocab;
    let width = lm_model.logits_width();
    for k in 0..plan.steps {
      lm_model.record_batch_step_fast(
        pass,
        lm_bufs,
        &active_lanes[..na],
        (out, k * na),
        pos,
        plan.max_pos + k,
      );
      pass.q35_argmax_b(
        &lm_bufs.logits,
        &lm_bufs.arg_scratch,
        out,
        crate::gpu::Q35ArgmaxArgs {
          batch: na,
          n: vocab,
          stride: width,
          out_off: (k + 1) * na,
          active_mask: compact,
        },
      );
      pass.q35_inc_pos(pos, lanes, phys);
    }
  }
}

impl SpeculativeLoop for MossWaveLoop<'_, '_, '_, '_> {
  type Recorded = crate::gpu::Recorded;
  type Output = Vec<f32>;
  type Error = crate::Error;

  fn active_mask(&self) -> LaneMask {
    LaneMask::from_slots(&self.slots)
  }

  fn budget(&self, mask: LaneMask, after: usize) -> usize {
    if mask.is_empty() {
      return 0;
    }
    // Non-discrete / integrated GPUs (and DX12 TDR watchdogs) stay at `AHEAD`.
    let ahead = if self.discrete { ahead_for(mask) } else { AHEAD };
    batch_budget(
      ahead,
      mask
        .iter()
        .filter_map(|l| self.slots[l])
        .map(|st| self.items[st.item].remaining_budget(after)),
    )
  }

  fn max_pos(&self) -> usize {
    active_max_pos(&self.slots)
  }

  fn record_fresh(&mut self, plan: BatchPlan) -> Self::Recorded {
    let na = plan.mask.len();
    write_active_positions(&self.slots, &mut self.pos_bits, 0);
    write_active_tokens(&self.slots, plan.mask, &mut self.tok_bits);
    let gpu = self.prefill.batched.gpu;
    gpu.write(&self.out_bufs[plan.ping], &self.tok_bits[..na]);
    gpu.write(&self.pos_bufs[plan.ping], &self.pos_bits);
    let (lm_model, lm_bufs, lanes) = (self.prefill.batched.lm, self.prefill.lm, self.lanes);
    let (out_buf, pos_buf) = (&self.out_bufs[plan.ping], &self.pos_bufs[plan.ping]);
    gpu.record(self.wave_groups, out_buf, &self.read_fast, (plan.steps + 1) * na, |pass| {
      Self::record_steps(lm_model, lm_bufs, lanes, pass, plan, out_buf, pos_buf);
    })
  }

  fn record_spec(&mut self, prev: BatchPlan, plan: BatchPlan) -> Option<Self::Recorded> {
    if plan.max_pos + plan.steps >= self.prefill.lm.cols {
      return None;
    }
    let na = plan.mask.len();
    write_active_positions(&self.slots, &mut self.pos_bits, prev.steps);
    let gpu = self.prefill.batched.gpu;
    gpu.write(&self.pos_bufs[plan.ping], &self.pos_bits);
    let (lm_model, lm_bufs, lanes) = (self.prefill.batched.lm, self.prefill.lm, self.lanes);
    let (prev_out, next_out, next_pos) =
      (&self.out_bufs[prev.ping], &self.out_bufs[plan.ping], &self.pos_bufs[plan.ping]);
    Some(gpu.record(self.wave_groups, next_out, &self.read_fast, (plan.steps + 1) * na, |pass| {
      pass.q35_copy_u32(prev_out, prev.steps * na, next_out, 0, na);
      Self::record_steps(lm_model, lm_bufs, lanes, pass, plan, next_out, next_pos);
    }))
  }

  fn on_wait(&mut self) {
    // The CPU waits for the GPU here anyway: compute the mel frames of the next queued windows
    // now, so refilling their lanes later is a move rather than an FFT. A probe that steals a slot
    // first just leaves the precomputed frames parked in its item.
    for &wi in self.order[*self.next_order..].iter().take(2) {
      if self.items[wi].budget > 0 {
        self.prefill.moss.precompute_pending(&mut self.items[wi]);
      }
    }
  }

  fn accept(&mut self, plan: BatchPlan, output: &Self::Output) -> bool {
    let na = plan.mask.len();
    let mut stopped = false;
    let store = &mut self.store;
    plan.mask.for_each_lane(|ci, lane| {
      let Some(mut st) = self.slots[lane].take() else { return };
      let item = &mut self.items[st.item];
      let WindowState::Active { guard, out, .. } = &mut item.state else {
        self.slots[lane] = Some(st);
        return;
      };
      let mut finished = false;
      for s in 0..plan.steps {
        let token = output[(s + 1) * na + ci].to_bits();
        if guard.push(out, token).is_some() {
          finished = true;
          break;
        }
        st.cur_tok = token;
        st.pos += 1;
      }
      if finished {
        if self.prefill.moss.collapse(item, store.as_deref_mut()) {
          self.free_probes.push(st.item);
        }
        stopped = true;
      } else {
        self.slots[lane] = Some(st);
      }
    });
    stopped
  }

  fn refill(&mut self) -> Result<bool> {
    // Refill free slots fairly with queued probes and remaining transcription windows, or stop
    // refilling transcription windows when an incompatible probe needs the arena directly.
    let mut to_refill: Vec<(usize, usize)> = Vec::new();
    for (lane, slot) in self.slots.iter().enumerate() {
      if slot.is_some() {
        continue;
      }
      if !*self.drain_for_probe
        && self.prefill.moss.probes.has_incompatible(
          self.max_enc_chunks,
          self.max_audio_cap,
          self.max_rows_cap,
          self.cap,
        )
      {
        *self.drain_for_probe = true;
      }
      let allow_probe = !*self.drain_for_probe
        && ((*self.next_order < self.order.len() && *self.consecutive_probes == 0)
          || (*self.next_order >= self.order.len() && *self.tail_probes < self.lanes));
      if allow_probe
        && let Some(job) = self.prefill.moss.probes.pop_fitting(
          self.max_enc_chunks,
          self.max_audio_cap,
          self.max_rows_cap,
          self.cap,
        )
      {
        let wi = alloc_probe_item(self.items, self.free_probes, job);
        if self.items[wi].budget == 0 {
          if self.prefill.moss.collapse(&mut self.items[wi], self.store.as_deref_mut()) {
            self.free_probes.push(wi);
          }
        } else {
          to_refill.push((lane, wi));
          if *self.next_order >= self.order.len() {
            *self.tail_probes += 1;
          } else {
            *self.consecutive_probes += 1;
          }
        }
        continue;
      }
      if *self.drain_for_probe {
        continue;
      }
      while *self.next_order < self.order.len() {
        let wi = self.order[*self.next_order];
        *self.next_order += 1;
        if self.items[wi].budget == 0 {
          continue;
        }
        to_refill.push((lane, wi));
        *self.consecutive_probes = 0;
        break;
      }
    }
    if to_refill.is_empty() {
      return Ok(false);
    }
    let gpu = self.prefill.batched.gpu;
    if to_refill.len() == 1 {
      let sids = self.slot_ids.get_or_insert_with(|| gpu.buffer(self.cap));
      let (lane, wi) = to_refill[0];
      let w = &mut self.items[wi];
      self.ids_bits.clear();
      self.ids_bits.resize(self.cap, 0.0);
      for (j, &id) in w.plan.text_ids.iter().enumerate() {
        self.ids_bits[j] = f32::from_bits(id);
      }
      gpu.write(sids, &self.ids_bits);
      self.prefill.prefill_one(self.wave_groups, w, lane, sids, 0, self.store.as_deref_mut())?;
      self.slots[lane] = Some(ActiveLane {
        item: wi,
        cur_tok: *w.plan.text_ids.last().unwrap(),
        pos: w.plan.prompt_len - 1,
        limit: w.budget,
      });
    } else {
      // Write each refilled lane's prompt IDs into `a.ids` at `lane * cap` (idle during decode)
      // and batch encoder chunks up to `batch_max` into one pass.
      self.ids_bits.clear();
      self.ids_bits.resize(self.ids_len, 0.0);
      for &(lane, wi) in &to_refill {
        for (j, &id) in self.items[wi].plan.text_ids.iter().enumerate() {
          self.ids_bits[lane * self.cap + j] = f32::from_bits(id);
        }
      }
      gpu.write(self.prefill.ids, &self.ids_bits);
      let mut idx = 0;
      while idx < to_refill.len() {
        let mut end = idx;
        let mut chunks_sum = 0usize;
        while end < to_refill.len() {
          let c = self.items[to_refill[end].1].chunk_toks.len();
          if end > idx && chunks_sum + c > self.max_enc_chunks {
            break;
          }
          chunks_sum += c;
          end += 1;
          if c > self.prefill.batch_max {
            break;
          }
        }
        let slice = &to_refill[idx..end];
        if slice.len() == 1
          || self.prefill.batch_max <= 1
          || slice.iter().any(|&(_, wi)| self.items[wi].chunk_toks.len() > self.prefill.batch_max)
        {
          for &(lane, wi) in slice {
            self.prefill.prefill_one(
              self.wave_groups,
              &mut self.items[wi],
              lane,
              self.prefill.ids,
              lane * self.cap,
              self.store.as_deref_mut(),
            )?;
          }
        } else {
          self.prefill.prefill_group(
            GroupScratch {
              groups: self.wave_groups,
              prefill_x: self.prefill_x,
              slots: &mut self.prefill_slots,
              copies: &mut self.copies,
            },
            self.items,
            slice.iter().copied(),
            self.cap,
            self.h,
            self.store.as_deref_mut(),
          )?;
        }
        idx = end;
      }
      for &(lane, wi) in &to_refill {
        self.slots[lane] = Some(ActiveLane {
          item: wi,
          cur_tok: *self.items[wi].plan.text_ids.last().unwrap(),
          pos: self.items[wi].plan.prompt_len - 1,
          limit: self.items[wi].budget,
        });
      }
    }
    Ok(true)
  }
}
