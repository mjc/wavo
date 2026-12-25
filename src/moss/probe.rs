// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Priority queue and handoff guards for language-detection probes that piggyback on active
//! MOSS batched GPU waves.

use std::collections::VecDeque;
use std::sync::mpsc::SyncSender;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use super::config::Ms;
use super::plan::Plan;
use crate::Transcript;
use crate::error::Result;

/// Priority queue of language-detection probes waiting to piggyback on an active GPU wave.
pub(super) struct ProbeQueue {
  state: Mutex<ProbeState>,
  pub(super) wake: Condvar,
}

#[derive(Default)]
pub(super) struct ProbeState {
  /// Number of `on_gpu_group` waves currently polling `queue`.
  pub(super) active_waves: usize,
  /// Number of incompatible or drained probes handed off to acquire `on.arena` directly.
  /// New `on_gpu_group` waves wait until this returns to zero so they cannot starve them.
  pub(super) waiting_direct: usize,
  pub(super) queue: VecDeque<ProbeJob>,
}

/// Result sent back to a queued language-detection probe caller.
pub(super) enum ProbeOutcome {
  Done(Result<Transcript>),
  /// Returned when the last active wave exited before popping this job, so the caller can reuse
  /// its precomputed mel buffer without recomputing it. When `direct` is `true`, the caller holds
  /// one `waiting_direct` ticket and acquires `on.arena` directly.
  Retry {
    mel: Vec<f32>,
    direct: bool,
  },
  /// Returned when a piggybacked probe exhausted its scaled token budget without EOS, so the
  /// caller retries at `max_budget` while reusing its precomputed mel buffer.
  RetryFullBudget(Vec<f32>),
}

pub(super) struct ProbeJob {
  pub(super) mel: Vec<f32>,
  pub(super) chunk_toks: Vec<usize>,
  pub(super) plan: Plan,
  pub(super) budget: usize,
  pub(super) max_budget: usize,
  pub(super) cols: usize,
  pub(super) clip_ms: Ms,
  pub(super) max_duration_ms: Ms,
  pub(super) reply: SyncSender<ProbeOutcome>,
}

impl ProbeQueue {
  pub(super) fn new() -> Self {
    Self { state: Mutex::new(ProbeState::default()), wake: Condvar::new() }
  }

  pub(super) fn lock(&self) -> MutexGuard<'_, ProbeState> {
    self.state.lock().unwrap_or_else(PoisonError::into_inner)
  }

  /// Waits outside `on.arena` while a drained incompatible probe holds a direct handoff ticket.
  pub(super) fn wait_turn(&self) {
    let state = self.lock();
    drop(self.wake.wait_while(state, |s| s.waiting_direct > 0));
  }

  /// Returns `true` when at least one drained probe still holds a direct handoff ticket.
  pub(super) fn has_waiting_direct(&self) -> bool {
    self.lock().waiting_direct > 0
  }

  fn job_fits(
    job: &ProbeJob,
    max_enc_chunks: usize,
    max_audio: usize,
    max_rows: usize,
    cap: usize,
  ) -> bool {
    let chunks = job.chunk_toks.len();
    let audio: usize = job.chunk_toks.iter().sum();
    chunks <= max_enc_chunks
      && audio <= max_audio
      && job.plan.prompt_len.saturating_sub(1) <= max_rows
      && job.cols <= cap
  }

  /// Pops the first queued probe that fits inside the active wave's arena and slot capacities.
  pub(super) fn pop_fitting(
    &self,
    max_enc_chunks: usize,
    max_audio: usize,
    max_rows: usize,
    cap: usize,
  ) -> Option<ProbeJob> {
    let mut state = self.lock();
    let pos = state
      .queue
      .iter()
      .position(|job| Self::job_fits(job, max_enc_chunks, max_audio, max_rows, cap))?;
    state.queue.remove(pos)
  }

  /// Returns `true` when at least one queued probe cannot fit this wave's arena or slot caps.
  pub(super) fn has_incompatible(
    &self,
    max_enc_chunks: usize,
    max_audio: usize,
    max_rows: usize,
    cap: usize,
  ) -> bool {
    let state = self.lock();
    state.queue.iter().any(|job| !Self::job_fits(job, max_enc_chunks, max_audio, max_rows, cap))
  }
}

/// Releases one `waiting_direct` ticket once a handed-off probe acquires `on.arena` or unwinds.
pub(super) struct DirectGuard<'a> {
  probes: &'a ProbeQueue,
  active: bool,
}

impl<'a> DirectGuard<'a> {
  pub(super) fn new(probes: &'a ProbeQueue) -> Self {
    Self { probes, active: true }
  }

  pub(super) fn release(&mut self) {
    if !self.active {
      return;
    }
    self.active = false;
    let mut state = self.probes.lock();
    state.waiting_direct = state.waiting_direct.saturating_sub(1);
    if state.waiting_direct == 0 {
      self.probes.wake.notify_all();
    }
  }
}

impl Drop for DirectGuard<'_> {
  fn drop(&mut self) {
    self.release();
  }
}

/// Marks one `on_gpu_group` wave as active and wakes waiting probes (clearing any unpopped jobs
/// with direct handoff tickets) when the last wave exits.
pub(super) struct WaveGuard<'a>(&'a ProbeQueue);

impl<'a> WaveGuard<'a> {
  pub(super) fn enter(probes: &'a ProbeQueue) -> Self {
    probes.lock().active_waves += 1;
    Self(probes)
  }
}

impl Drop for WaveGuard<'_> {
  fn drop(&mut self) {
    let mut state = self.0.lock();
    state.active_waves = state.active_waves.saturating_sub(1);
    if state.active_waves == 0 {
      while let Some(job) = state.queue.pop_front() {
        if job.reply.send(ProbeOutcome::Retry { mel: job.mel, direct: true }).is_ok() {
          state.waiting_direct += 1;
        }
      }
      self.0.wake.notify_all();
    }
  }
}

#[cfg(test)]
mod tests {
  use std::sync::mpsc;

  use super::*;

  #[test]
  fn probe_queue_filters_by_capacity_and_returns_mel_on_last_wave_exit() {
    let q = ProbeQueue::new();
    let job = |chunks: usize, prompt_len: usize, cols: usize, marker: f32| {
      let (tx, rx) = mpsc::sync_channel(1);
      let plan =
        Plan { text_ids: Vec::new(), text_spans: Vec::new(), audio_copies: Vec::new(), prompt_len };
      let job = ProbeJob {
        mel: vec![marker],
        chunk_toks: vec![100; chunks],
        plan,
        budget: 512,
        max_budget: 2048,
        cols,
        clip_ms: Ms::new(15_000),
        max_duration_ms: Ms::new(25_000),
        reply: tx,
      };
      (job, rx)
    };

    let (big, rx_big) = job(3, 500, 2048, 1.0);
    let (small, rx_small) = job(1, 200, 1024, 2.0);
    let (small2, rx_small2) = job(1, 250, 1024, 3.0);
    {
      let mut s = q.lock();
      s.queue.push_back(big);
      s.queue.push_back(small);
      s.queue.push_back(small2);
    }

    let g1 = WaveGuard::enter(&q);
    let g2 = WaveGuard::enter(&q);
    assert_eq!(q.lock().active_waves, 2);
    assert!(q.has_incompatible(2, 200, 400, 1536));

    // Oversized job is skipped while fitting job pops in FIFO order.
    let popped = q.pop_fitting(2, 200, 400, 1536).unwrap();
    assert_eq!(popped.plan.prompt_len, 200);
    assert_eq!(popped.mel, vec![2.0]);
    drop(popped);
    assert!(rx_small.try_recv().is_err());

    // Dropping one of two wave guards leaves remaining jobs queued.
    drop(g1);
    assert_eq!(q.lock().active_waves, 1);
    assert_eq!(q.lock().queue.len(), 2);

    // Dropping the last wave guard returns unpopped mel buffers with direct handoff tickets.
    drop(g2);
    assert_eq!(q.lock().active_waves, 0);
    assert_eq!(q.lock().waiting_direct, 2);
    assert!(q.lock().queue.is_empty());
    assert!(matches!(
      rx_big.try_recv(),
      Ok(ProbeOutcome::Retry { mel, direct: true }) if mel == vec![1.0]
    ));
    assert!(matches!(
      rx_small2.try_recv(),
      Ok(ProbeOutcome::Retry { mel, direct: true }) if mel == vec![3.0]
    ));
    drop(DirectGuard::new(&q));
    assert_eq!(q.lock().waiting_direct, 1);
    drop(DirectGuard::new(&q));
    assert_eq!(q.lock().waiting_direct, 0);
    q.wait_turn();
  }
}
