// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Batched multi-window GPU wave decoding (`on_gpu_group`) with continuous slot refill,
//! live-lane compaction, and piggybacked language-detection probes. Requires a [`Batched`]
//! proof value so it can never run with the Neural Engine encoder.

use std::sync::mpsc::SyncSender;
use std::sync::{Mutex, MutexGuard, PoisonError};

use super::Moss;
use super::arena::{Arena, Batched, EncArena, EncBuffers, alloc_enc_arena, ensure_prefill_x};
use super::config::{AHEAD, AHEAD_WIDE, Config, Ms, ahead_for, lane_mask, lane_set};
use super::encoder::{Adaptor, AudioEncoder, encode_chunks_and_adapt};
use super::guard::DecodeGuard;
use super::plan::{Plan, Prepared, WindowOutput};
use super::probe::{ProbeJob, ProbeOutcome, WaveGuard};
use crate::Transcript;
use crate::error::Result;
use crate::gpu::{Buffer, DeviceKind, Gpu, Groups, Pass};
use crate::qwen3::lm::{Buffers as LmBuffers, Lm, PrefillLane};
use crate::transformer::rope_table;

/// Input for a `Pending` wave item: borrowed PCM from a transcription wave, or precomputed mel
/// frames owned by a piggybacked probe.
enum PendingInput<'a> {
  Pcm(&'a [f32]),
  Mel(Vec<f32>),
}

/// Lifecycle of one window inside a batched GPU wave:
/// `Pending` (queued PCM slice or precomputed mel) -> `Active` (mel frames and decode guard in a
/// slot) -> `Done` (mel frames dropped, compact speaker profiles stored).
enum WindowState<'a> {
  Pending(PendingInput<'a>),
  Active {
    mel: Vec<f32>,
    guard: DecodeGuard<'a>,
    out: Vec<u32>,
  },
  Done(WindowOutput),
  /// Scaled token budget filled without EOS; retry at `max_budget` after the wave exits.
  Retry,
  /// Transient placeholder while moving an owned `Mel` buffer out of `Pending` into `Active`.
  Empty,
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
  /// When `Some`, this slot holds a piggybacked language-detection probe whose transcript is sent
  /// straight to the caller instead of the wave's return vector.
  probe: Option<SyncSender<ProbeOutcome>>,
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
      probe: None,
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
      probe: Some(job.reply),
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
struct PrefillSlot {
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
  /// with more chunks than `batch` is skipped here and stays for `prefill_one`.
  fn prefill_with_adaptor(
    &self,
    pass: &mut Pass,
    enc: &EncArena,
    encoder: &AudioEncoder,
    adaptor: &Adaptor,
    batch: usize,
    slots: &[PrefillSlot],
  ) {
    let (mels, mel_frames, d, src, merge, h) =
      (self.mels(), self.mel_frames(), self.d(), self.src(), self.merge(), self.h());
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
      let mut staged = Vec::with_capacity(take);
      for (k, &slot) in slots[i..i + take].iter().enumerate() {
        let chunks = &self.items[slot.item].chunk_toks;
        let mut copies = Vec::with_capacity(chunks.len());
        let mut dst = 0;
        for &toks in chunks {
          let enc_frames = toks * merge;
          copies.push((y * src, dst, enc_frames));
          dst += enc_frames;
          y += 1;
        }
        pass.copy_rows(&enc.enc_t.y, &enc.adaptor_in, &copies, d);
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
  /// Transitions a `Pending` wave item to `Active`, computing mel frames only for borrowed PCM
  /// and moving precomputed probe mel frames in without copying.
  fn activate<'a, 'b>(&'a self, item: &'b mut WaveItem<'a>) -> &'b [f32] {
    if matches!(item.state, WindowState::Pending(_)) {
      let mel = match std::mem::replace(&mut item.state, WindowState::Empty) {
        WindowState::Pending(PendingInput::Pcm(pcm)) => self.compute_window_mel(pcm),
        WindowState::Pending(PendingInput::Mel(mel)) => mel,
        _ => unreachable!(),
      };
      let guard = DecodeGuard::new(
        &self.tok,
        self.cfg.eos_token_id,
        item.budget,
        Some(item.max_duration_ms.get()),
      );
      item.state = WindowState::Active { mel, guard, out: Vec::new() };
    }
    match &item.state {
      WindowState::Active { mel, .. } => mel,
      WindowState::Done(_) | WindowState::Retry => {
        unreachable!("finished wave item re-entered a GPU slot")
      }
      WindowState::Pending(_) | WindowState::Empty => unreachable!(),
    }
  }

  /// Collapses an `Active` wave item into `Done(WindowOutput)`, freeing its mel frames and decode
  /// state immediately. Piggybacked probes send their transcript (or retry request on scaled
  /// budget exhaustion) straight to their reply channel. Returns `true` when a probe slot was
  /// collapsed so the wave can recycle its entry.
  fn collapse(&self, item: &mut WaveItem<'_>) -> bool {
    if let Some(tx) = item.probe.take() {
      let retry_mel = match &mut item.state {
        WindowState::Active { mel, out, .. }
          if out.len() >= item.budget
            && item.budget < item.max_budget
            && out.last().copied() != Some(self.cfg.eos_token_id) =>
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
      item.state = WindowState::Done(self.empty_output());
      return true;
    }
    let output = match &item.state {
      WindowState::Active { out, .. }
        if out.len() >= item.budget
          && item.budget < item.max_budget
          && out.last().copied() != Some(self.cfg.eos_token_id) =>
      {
        // Drop mel frames now and retry at `max_budget` via the single-window path once the wave
        // finishes, keeping batched and singleton decode semantics identical.
        item.state = WindowState::Retry;
        return false;
      }
      WindowState::Active { mel, out, .. } => {
        self.finish_window(item.clip_ms, item.max_duration_ms, out, mel)
      }
      WindowState::Pending(_) | WindowState::Empty => self.empty_output(),
      WindowState::Done(_) | WindowState::Retry => return false,
    };
    item.state = WindowState::Done(output);
    false
  }

  /// Consumes a probe wave item into its [`Transcript`].
  fn finish_probe(&self, item: WaveItem<'_>) -> Transcript {
    match item.state {
      WindowState::Active { out, .. } => {
        let (raw, segments) = self.window_text(item.clip_ms, item.max_duration_ms, &out);
        self.transcript_from_window(raw, segments, item.clip_ms, None)
      }
      WindowState::Pending(_) | WindowState::Done(_) | WindowState::Retry | WindowState::Empty => {
        Transcript::default()
      }
    }
  }

  /// Consumes a wave item into its [`WindowOutput`], collapsing it if still active.
  fn finish_item(&self, item: WaveItem<'_>) -> WindowOutput {
    match item.state {
      WindowState::Done(output) => output,
      WindowState::Active { mel, out, .. } => {
        self.finish_window(item.clip_ms, item.max_duration_ms, &out, &mel)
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

  /// Activates each slot's item mel and stacks it into `enc_mels` at the slot's offset.
  fn stage_mels<'a>(
    &'a self,
    gpu: &Gpu,
    enc: &EncArena,
    items: &mut [WaveItem<'a>],
    slots: &[PrefillSlot],
  ) {
    let (mel_frames, mels) = (self.cfg.frontend.nb_max_frames, self.cfg.audio.mel_bins);
    for slot in slots {
      let mel = self.activate(&mut items[slot.item]);
      gpu.write_at(&enc.enc_mels, slot.mel * mel_frames * mels, mel);
    }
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
    // Group consecutive non-silent windows into waves of up to `MAX_WAVE` so `on_gpu_group`
    // sizes capacity from the whole wave (never stranding a singleton window when `cols` steps
    // up by one 256-token bucket) and refills slots continuously as lanes finish.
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
        // windows[i] is silent: it has no output of its own.
        out.push(self.empty_output());
        i += 1;
        continue;
      }
      if group.len() == 1 {
        // One window at a time keeps the single-window path exact.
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
        // Emit the silent window that ended the group now, keeping the output order.
        out.push(self.empty_output());
        i = j + 1;
      } else {
        i = j;
      }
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
    let gpu = batched.gpu;
    // Schedule longest prompts first (LPT) so long windows enter slots immediately and shorter
    // windows fill tails, while writing outputs back into `items[wi]` in chronological order.
    let mut order: Vec<usize> = (0..group.len()).collect();
    order.sort_by(|&a, &b| group[b].plan.prompt_len.cmp(&group[a].plan.prompt_len).then(a.cmp(&b)));

    let group_len = group.len();
    let group_cols: Vec<usize> = group.iter().map(|w| w.cols).collect();
    let group_pcm: Vec<&'a [f32]> = group.iter().map(|w| w.pcm).collect();
    let h = self.cfg.text.hidden;
    let hd = self.cfg.audio.d_model / self.cfg.audio.heads;

    let mut items: Vec<WaveItem<'a>> = group
      .into_iter()
      .map(|p| {
        let max_budget =
          (self.cfg.default_max_new_tokens as usize).min(self.max_ctx - p.plan.prompt_len);
        let mut item = WaveItem::from(p);
        item.max_budget = max_budget;
        item
      })
      .collect();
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

      // Each initial lane's prompt, lane-major, with room for its generated tokens after it.
      let mut bits = vec![0.0f32; ids_len];
      for (lane, &wi) in init.iter().enumerate() {
        for (j, &id) in items[wi].plan.text_ids.iter().enumerate() {
          bits[lane * cap + j] = f32::from_bits(id);
        }
      }
      gpu.write(&a.ids, &bits);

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
      if grouped {
        let mut slots = Vec::with_capacity(lanes);
        let mut mel = 0;
        for (lane, &wi) in init.iter().enumerate() {
          if small[lane] {
            slots.push(PrefillSlot { lane, ids: lane * cap, item: wi, mel });
            mel += items[wi].chunk_toks.len();
          }
        }
        // Slot 0 always uses `a.lm.x`.
        let need_x = batch_max.saturating_sub(1);
        ensure_prefill_x(&mut prefill_x, gpu, a.lm.rows, h, need_x);
        self.stage_mels(gpu, enc, &mut items, &slots);
        let batch = PrefillBatch {
          cfg: &self.cfg,
          lm_model: batched.lm,
          items: &items,
          ids: &a.ids,
          x: &prefill_x,
          adaptor_h: &a.adaptor_h,
          lm: &a.lm,
          lm_x: &a.lm.x,
        };
        gpu.run(&mut wave_groups, &a.ids, &a.read, 1, |pass| {
          batch.prefill_with_adaptor(pass, enc, batched.encoder, batched.adaptor, batch_max, &slots)
        })?;
      }
      let prefill_one = |groups: &mut Groups,
                         w: &mut WaveItem<'a>,
                         lane: usize,
                         id_src: &Buffer,
                         id_base: usize|
       -> Result<()> {
        let mel = self.activate(w);
        gpu.write(&enc.enc_mels, mel);
        let w: &WaveItem<'a> = w;
        gpu.run(groups, &a.ids, &a.read, 1, |pass| {
          encode_chunks_and_adapt(
            pass,
            &self.cfg,
            batch_max,
            enc,
            batched.encoder,
            batched.adaptor,
            &w.chunk_toks,
            &a.adaptor_h,
          );
          let batch = PrefillBatch {
            cfg: &self.cfg,
            lm_model: batched.lm,
            items: std::slice::from_ref(w),
            ids: id_src,
            x: &[],
            adaptor_h: &a.adaptor_h,
            lm: &a.lm,
            lm_x: &a.lm.x,
          };
          let slot = PrefillSlot { lane, ids: id_base, item: 0, mel: 0 };
          let prefill = batch.stage(pass, slot, &a.lm.x).rows;
          batched.lm.record_rows_at(pass, &a.lm, prefill, 0, lane);
        })?;
        Ok(())
      };

      for (lane, &wi) in init.iter().enumerate() {
        if grouped && small[lane] {
          continue;
        }
        prefill_one(&mut wave_groups, &mut items[wi], lane, &a.ids, lane * cap)?;
      }

      // Steps for all active slots using contiguous `qwen3_batch.wgsl` kernels (GQA-paired
      // attention, fused Q/K norm + RoPE + pack, 2-stage batched argmax, compact readback),
      // live-lane compaction (finished lanes consume zero projection/attention work), per-ping
      // bind-group caches, and continuous slot refill as queued windows become ready.
      let vocab = batched.lm.vocab;
      let width = batched.lm.logits_width();
      // Records `n` batched steps over `active` lanes into `out`, at positions from `pos0`.
      let record_steps = |pass: &mut Pass,
                          active: &[usize],
                          mask: u32,
                          out: &Buffer,
                          pos: &Buffer,
                          pos0: usize,
                          n: usize| {
        let na = active.len();
        for k in 0..n {
          batched.lm.record_batch_step_fast(pass, &a.lm, active, (out, k * na), pos, pos0 + k);
          pass.q35_argmax_b(
            &a.lm.logits,
            &a.lm.arg_scratch,
            out,
            na,
            vocab,
            width,
            (k + 1) * na,
            lane_mask(na),
          );
          pass.q35_inc_pos(pos, lanes, mask);
        }
      };
      let mut slot_item: Vec<Option<usize>> = init.iter().map(|&wi| Some(wi)).collect();
      let mut slot_ids: Option<Buffer> = (items.len() > lanes).then(|| gpu.buffer(cap));
      let mut cur_tok: Vec<u32> =
        init.iter().map(|&wi| *items[wi].plan.text_ids.last().unwrap()).collect();
      let mut cur_pos: Vec<usize> = init.iter().map(|&wi| items[wi].plan.prompt_len - 1).collect();
      let mut active_mask: u32 = 0;
      for (lane, &wi) in init.iter().enumerate() {
        if items[wi].budget > 0 {
          active_mask |= 1u32 << lane;
        } else {
          if self.collapse(&mut items[wi]) && wi >= group_len {
            free_probes.push(wi);
          }
          slot_item[lane] = None;
        }
      }
      let (out_bufs, pos_bufs, read_fast, wave_cap) = match a.wave_out.take() {
        Some((ob, pb, rf, cap)) if cap >= lanes => (ob, pb, rf, cap),
        _ => (
          [gpu.buffer((AHEAD_WIDE + 1) * lanes), gpu.buffer((AHEAD_WIDE + 1) * lanes)],
          [gpu.buffer(lanes), gpu.buffer(lanes)],
          gpu.readback((AHEAD_WIDE + 1) * lanes),
          lanes,
        ),
      };
      let mut tok_bits = vec![0.0f32; lanes];
      let mut pos_bits = vec![0.0f32; lanes];
      let mut ping = 0usize;

      let discrete = gpu.info().kind == DeviceKind::DiscreteGpu;
      let batch_len =
        |items: &[WaveItem<'_>], slots: &[Option<usize>], mask: u32, after: usize| -> usize {
          if mask == 0 {
            return 0;
          }
          // Non-discrete / integrated GPUs (and DX12 TDR watchdogs) stay at `AHEAD`.
          let ahead = if discrete { ahead_for(mask) } else { AHEAD };
          ahead.min(
            slots
              .iter()
              .enumerate()
              .filter_map(|(l, &opt)| lane_set(mask, l).then_some(opt?))
              .map(|wi| items[wi].remaining_budget(after))
              .min()
              .unwrap_or(0),
          )
        };

      struct Pending {
        rec: crate::gpu::Recorded,
        n: usize,
        max_pos: usize,
        active_mask: u32,
        active_lanes: Vec<usize>,
        ping: usize,
      }
      let mut pending: Option<Pending> = None;

      while active_mask != 0 {
        let (rec, cur_n, rec_mask, rec_lanes, cur_ping) = if let Some(p) = pending.take() {
          (p.rec, p.n, p.active_mask, p.active_lanes, p.ping)
        } else {
          let n = batch_len(&items, &slot_item, active_mask, 0);
          if n == 0 {
            break;
          }
          let mut active_lanes = Vec::with_capacity(lanes);
          let mut max_pos = 0usize;
          for lane in 0..lanes {
            pos_bits[lane] = f32::from_bits(cur_pos[lane] as u32);
            if lane_set(active_mask, lane) {
              tok_bits[active_lanes.len()] = f32::from_bits(cur_tok[lane]);
              active_lanes.push(lane);
              max_pos = max_pos.max(cur_pos[lane]);
            }
          }
          let na = active_lanes.len();
          gpu.write(&out_bufs[ping], &tok_bits[..na]);
          gpu.write(&pos_bufs[ping], &pos_bits);
          let rec =
            gpu.record(&mut wave_groups, &out_bufs[ping], &read_fast, (n + 1) * na, |pass| {
              record_steps(
                pass,
                &active_lanes,
                active_mask,
                &out_bufs[ping],
                &pos_bufs[ping],
                max_pos,
                n,
              );
            });
          (rec, n, active_mask, active_lanes, ping)
        };

        let na = rec_lanes.len();
        let alt_ping = 1 - cur_ping;
        let mut next: Option<Pending> = None;
        let got = gpu.finish(rec, || {
          let next_n = batch_len(&items, &slot_item, rec_mask, cur_n);
          if next_n == 0 {
            return;
          }
          let mut next_max_pos = 0usize;
          for lane in 0..lanes {
            if lane_set(rec_mask, lane) {
              let pos_after = cur_pos[lane] + cur_n;
              next_max_pos = next_max_pos.max(pos_after);
              pos_bits[lane] = f32::from_bits(pos_after as u32);
            } else {
              pos_bits[lane] = f32::from_bits(cur_pos[lane] as u32);
            }
          }
          if next_max_pos + next_n >= a.lm.cols {
            return;
          }
          gpu.write(&pos_bufs[alt_ping], &pos_bits);
          let rec2 = gpu.record(
            &mut wave_groups,
            &out_bufs[alt_ping],
            &read_fast,
            (next_n + 1) * na,
            |pass| {
              pass.q35_copy_u32(&out_bufs[cur_ping], cur_n * na, &out_bufs[alt_ping], 0, na);
              record_steps(
                pass,
                &rec_lanes,
                rec_mask,
                &out_bufs[alt_ping],
                &pos_bufs[alt_ping],
                next_max_pos,
                next_n,
              );
            },
          );
          next = Some(Pending {
            rec: rec2,
            n: next_n,
            max_pos: next_max_pos,
            active_mask: rec_mask,
            active_lanes: rec_lanes.clone(),
            ping: alt_ping,
          });
          // The CPU waits for the GPU here anyway: compute the mel frames of the next queued
          // windows now, so refilling their lanes later is a move rather than an FFT. A probe
          // that steals a slot first just leaves the precomputed frames parked in its item.
          for &wi in order[next_order..].iter().take(2) {
            if items[wi].budget > 0
              && matches!(items[wi].state, WindowState::Pending(PendingInput::Pcm(_)))
            {
              let _ = self.activate(&mut items[wi]);
            }
          }
        })?;

        let mut stopped = false;
        for (ci, &lane) in rec_lanes.iter().enumerate() {
          let Some(wi) = slot_item[lane] else { continue };
          let item = &mut items[wi];
          let WindowState::Active { guard, out, .. } = &mut item.state else {
            continue;
          };
          let mut finished = false;
          for s in 0..cur_n {
            let token = got[(s + 1) * na + ci].to_bits();
            if guard.push(out, token) {
              finished = true;
              break;
            }
            cur_tok[lane] = token;
            cur_pos[lane] += 1;
          }
          if finished {
            if self.collapse(item) && wi >= group_len {
              free_probes.push(wi);
            }
            active_mask &= !(1u32 << lane);
            slot_item[lane] = None;
            stopped = true;
          }
        }

        // Refill free slots fairly with queued probes and remaining transcription windows, or stop
        // refilling transcription windows when an incompatible probe needs the arena directly.
        let mut refilled = false;
        {
          let mut to_refill: Vec<(usize, usize)> = Vec::new();
          for (lane, slot) in slot_item.iter().enumerate() {
            if slot.is_some() {
              continue;
            }
            if !drain_for_probe
              && self.probes.has_incompatible(max_enc_chunks, max_audio_cap, max_rows_cap, cap)
            {
              drain_for_probe = true;
            }
            let allow_probe = !drain_for_probe
              && ((next_order < order.len() && consecutive_probes == 0)
                || (next_order >= order.len() && tail_probes < lanes));
            if allow_probe
              && let Some(job) =
                self.probes.pop_fitting(max_enc_chunks, max_audio_cap, max_rows_cap, cap)
            {
              let wi = alloc_probe_item(&mut items, &mut free_probes, job);
              if items[wi].budget == 0 {
                if self.collapse(&mut items[wi]) && wi >= group_len {
                  free_probes.push(wi);
                }
              } else {
                to_refill.push((lane, wi));
                if next_order >= order.len() {
                  tail_probes += 1;
                } else {
                  consecutive_probes += 1;
                }
              }
              continue;
            }
            if drain_for_probe {
              continue;
            }
            while next_order < order.len() {
              let wi = order[next_order];
              next_order += 1;
              if items[wi].budget == 0 {
                continue;
              }
              to_refill.push((lane, wi));
              consecutive_probes = 0;
              break;
            }
          }
          if to_refill.len() == 1 {
            let sids = slot_ids.get_or_insert_with(|| gpu.buffer(cap));
            let (lane, wi) = to_refill[0];
            let w = &mut items[wi];
            let mut rbits = vec![0.0f32; cap];
            for (j, &id) in w.plan.text_ids.iter().enumerate() {
              rbits[j] = f32::from_bits(id);
            }
            gpu.write(sids, &rbits);
            prefill_one(&mut wave_groups, w, lane, sids, 0)?;
            slot_item[lane] = Some(wi);
            cur_tok[lane] = *w.plan.text_ids.last().unwrap();
            cur_pos[lane] = w.plan.prompt_len - 1;
            active_mask |= 1u32 << lane;
            refilled = true;
          } else if to_refill.len() > 1 {
            // Write each refilled lane's prompt IDs into `a.ids` at `lane * cap` (idle during
            // decode) and batch encoder chunks up to `batch_max` into one pass.
            let mut r_bits = vec![0.0f32; ids_len];
            for &(lane, wi) in &to_refill {
              for (j, &id) in items[wi].plan.text_ids.iter().enumerate() {
                r_bits[lane * cap + j] = f32::from_bits(id);
              }
            }
            gpu.write(&a.ids, &r_bits);
            let mut idx = 0;
            while idx < to_refill.len() {
              let mut end = idx;
              let mut chunks_sum = 0usize;
              while end < to_refill.len() {
                let c = items[to_refill[end].1].chunk_toks.len();
                if end > idx && chunks_sum + c > max_enc_chunks {
                  break;
                }
                chunks_sum += c;
                end += 1;
                if c > batch_max {
                  break;
                }
              }
              let slice = &to_refill[idx..end];
              if slice.len() == 1
                || batch_max <= 1
                || slice.iter().any(|&(_, wi)| items[wi].chunk_toks.len() > batch_max)
              {
                for &(lane, wi) in slice {
                  prefill_one(&mut wave_groups, &mut items[wi], lane, &a.ids, lane * cap)?;
                }
              } else {
                let mut slots = Vec::with_capacity(slice.len());
                let mut mel = 0;
                for &(lane, wi) in slice {
                  slots.push(PrefillSlot { lane, ids: lane * cap, item: wi, mel });
                  mel += items[wi].chunk_toks.len();
                }
                // Slot 0 always uses `a.lm.x`.
                let need_x = batch_max.saturating_sub(1);
                ensure_prefill_x(&mut prefill_x, gpu, a.lm.rows, h, need_x);
                self.stage_mels(gpu, enc, &mut items, &slots);
                let batch = PrefillBatch {
                  cfg: &self.cfg,
                  lm_model: batched.lm,
                  items: &items,
                  ids: &a.ids,
                  x: &prefill_x,
                  adaptor_h: &a.adaptor_h,
                  lm: &a.lm,
                  lm_x: &a.lm.x,
                };
                gpu.run(&mut wave_groups, &a.ids, &a.read, 1, |pass| {
                  batch.prefill_with_adaptor(
                    pass,
                    enc,
                    batched.encoder,
                    batched.adaptor,
                    batch_max,
                    &slots,
                  )
                })?;
              }
              idx = end;
            }
            for &(lane, wi) in &to_refill {
              slot_item[lane] = Some(wi);
              cur_tok[lane] = *items[wi].plan.text_ids.last().unwrap();
              cur_pos[lane] = items[wi].plan.prompt_len - 1;
              active_mask |= 1u32 << lane;
            }
            refilled = true;
          }
        }

        let now = batch_len(&items, &slot_item, active_mask, 0);
        if let Some(nr) = next {
          let mut max_pos2 = 0usize;
          for (lane, &pos) in cur_pos.iter().enumerate().take(lanes) {
            if lane_set(active_mask, lane) {
              max_pos2 = max_pos2.max(pos);
            }
          }
          if !stopped
            && !refilled
            && active_mask == nr.active_mask
            && now == nr.n
            && max_pos2 == nr.max_pos
          {
            ping = nr.ping;
            pending = Some(nr);
          } else {
            drop(nr);
            ping = alt_ping;
          }
        } else {
          ping = alt_ping;
        }
      }
      a.wave_groups = wave_groups;
      a.wave_out = Some((out_bufs, pos_bufs, read_fast, wave_cap));
      a.prefill_x = prefill_x;
      drop(_wave);
      drop(guard);
    }
    let mut out = Vec::with_capacity(group_len);
    for (idx, mut item) in items.into_iter().enumerate() {
      if idx < group_len {
        if matches!(item.state, WindowState::Retry) {
          let budget = item.max_budget;
          let cols = (item.plan.prompt_len + budget).next_multiple_of(256).min(self.max_ctx);
          let prep = Prepared {
            pcm: group_pcm[idx],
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
          out.push(self.finish_item(item));
        }
      } else if let Some(tx) = item.probe.take() {
        let _ = tx.send(ProbeOutcome::Done(Ok(self.finish_probe(item))));
      }
    }
    Ok(out)
  }
}
