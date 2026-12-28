// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Overlapping windowed inference and cross-window speaker stitching for MOSS-Transcribe-Diarize.

use std::collections::{HashMap, HashSet};
use std::ops::{ControlFlow, Range};

use super::Moss;
use super::encoder::{is_silent, is_silent_i16};
use super::parse::{GlobalSpeaker, LocalSpeaker, Segment, to_transcript};
use crate::error::{Error, Result};
use crate::redimnet::SpanReservoir;
use crate::speakers::{apply_speaker_map, apply_speaker_map_slice};
use crate::split::{MIN_MS, MIN_TAIL};
use crate::whisper::frontend::HOP;
use crate::{Piece, Transcript, Utterance};

/// Private scratch store for spooled MOSS streaming windows (implemented by `wavo serve` using
/// an unlinked `TempSpool` so the library itself performs no filesystem I/O).
#[doc(hidden)]
pub trait _WaveStore: Send {
  /// Appends `bytes` and returns the byte offset where they were written.
  fn write(&mut self, bytes: &[u8]) -> Result<u64>;
  /// Reads exactly `dst.len()` bytes starting at `offset`.
  fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<()>;
  /// Discards all stored bytes for the next wave.
  fn reset(&mut self) -> Result<()>;
}

/// Lossless rolling sample buffer for [`Stream`]: native `i16` for 16-bit PCM WAV / raw PCM16,
/// full-precision `f32` for every other audio format.
enum SampleBuf {
  Empty,
  F32(Vec<f32>),
  I16(Vec<i16>),
}

impl SampleBuf {
  fn len(&self) -> usize {
    match self {
      Self::Empty => 0,
      Self::F32(v) => v.len(),
      Self::I16(v) => v.len(),
    }
  }

  fn is_i16(&self) -> bool {
    matches!(self, Self::I16(_))
  }

  fn promote_f32(&mut self) -> &mut Vec<f32> {
    match self {
      Self::F32(v) => v,
      Self::Empty => {
        *self = Self::F32(Vec::new());
        let Self::F32(v) = self else { unreachable!() };
        v
      }
      Self::I16(v) => {
        let converted: Vec<f32> = v.iter().map(|&s| f32::from(s) / 32768.0).collect();
        *self = Self::F32(converted);
        let Self::F32(v) = self else { unreachable!() };
        v
      }
    }
  }

  fn push_f32(&mut self, samples: &[f32], cap: Option<usize>) {
    let v = self.promote_f32();
    match cap {
      Some(limit) => extend_stream_buf(v, samples, limit),
      None => v.extend_from_slice(samples),
    }
  }

  fn push_owned_f32(&mut self, samples: Vec<f32>, cap: Option<usize>) {
    match self {
      Self::Empty => *self = Self::F32(samples),
      Self::F32(v) if v.is_empty() && samples.capacity() >= v.capacity() => *v = samples,
      Self::F32(v) => match cap {
        Some(limit) => extend_stream_buf(v, &samples, limit),
        None => v.extend_from_slice(&samples),
      },
      Self::I16(_) => self.push_f32(&samples, cap),
    }
  }

  fn push_i16(&mut self, samples: &[i16], cap: Option<usize>) {
    match self {
      Self::Empty => {
        let mut v = Vec::new();
        match cap {
          Some(limit) => extend_stream_buf_i16(&mut v, samples, limit),
          None => v.extend_from_slice(samples),
        }
        *self = Self::I16(v);
      }
      Self::I16(v) => match cap {
        Some(limit) => extend_stream_buf_i16(v, samples, limit),
        None => v.extend_from_slice(samples),
      },
      Self::F32(v) => {
        for &s in samples {
          v.push(f32::from(s) / 32768.0);
        }
      }
    }
  }

  fn push_owned_i16(&mut self, samples: Vec<i16>, cap: Option<usize>) {
    match self {
      Self::Empty => *self = Self::I16(samples),
      Self::I16(v) if v.is_empty() && samples.capacity() >= v.capacity() => *v = samples,
      _ => self.push_i16(&samples, cap),
    }
  }

  fn drain_prefix(&mut self, n: usize, shrink_cap: Option<usize>) {
    match self {
      Self::Empty => {}
      Self::F32(v) => {
        v.drain(..n);
        if let Some(cap) = shrink_cap
          && v.len() <= cap
          && v.capacity() > cap.saturating_add(cap / 2)
        {
          v.shrink_to(cap);
        }
      }
      Self::I16(v) => {
        v.drain(..n);
        if let Some(cap) = shrink_cap
          && v.len() <= cap
          && v.capacity() > cap.saturating_add(cap / 2)
        {
          v.shrink_to(cap);
        }
      }
    }
  }

  fn is_range_silent(&self, range: &Range<usize>) -> bool {
    match self {
      Self::Empty => true,
      Self::F32(v) => is_silent(&v[range.clone()]),
      Self::I16(v) => is_silent_i16(&v[range.clone()]),
    }
  }

  fn range_bytes(&self, range: &Range<usize>) -> &[u8] {
    match self {
      Self::Empty => &[],
      Self::F32(v) => bytemuck::cast_slice(&v[range.clone()]),
      Self::I16(v) => bytemuck::cast_slice(&v[range.clone()]),
    }
  }
}

/// One window staged in a [`_WaveStore`] while waiting for a full GPU wave.
#[derive(Debug, Clone)]
pub(super) struct StagedWindow {
  plan: WindowPlan,
  pub(super) win_start_ms: u32,
  pub(super) win_end_ms: u32,
  pub(super) offset: u64,
  pub(super) len: usize,
  pub(super) pcm16: bool,
  pub(super) silent: bool,
}

/// Total overlap between consecutive windows, in milliseconds (half before and half after each
/// quiet cut chosen by [`crate::split`]).
const OVERLAP_MS: u32 = 10_000;
/// Minimum weighted overlap score (in ms) to link speakers directly across a window boundary.
const MIN_OVERLAP_SCORE: f64 = 150.0;
/// Minimum non-overlapping mel frames (10 ms each) required for voice-profile fallback matching.
const MIN_PROFILE_FRAMES: usize = 50;
/// Maximum silence gap (ms) packed together in a single VAD piece for MOSS so utterances do not
/// stretch across long removed pauses.
const MAX_VAD_GAP_MS: usize = 5_000;
/// Minimum cosine similarity between zero-mean mel centroids for cross-gap speaker linking.
const MIN_PROFILE_COS: f64 = 0.90;
/// Minimum Pearson correlation across mel bins when a sole speaker centroid matches the global
/// speech background (making `centered_cosine` degenerate at 0).
const MIN_SINGLE_COS: f64 = 0.95;
/// Cosine threshold above which two existing global centroids are treated as the same voice cluster
/// so duplicate centroids do not block each other's margin check.
const SAME_CLUSTER_COS: f64 = 0.85;
/// Maximum cosine gap below the best match within which an earlier canonical global ID is chosen.
const CLUSTER_TIE_SLACK: f64 = 0.02;
/// Required lead over the second-best distinct speaker centroid to prevent ambiguous merges.
const MIN_PROFILE_MARGIN: f64 = 0.05;
/// Minimum zero-mean mel cosine similarity to merge two global profiles across an episode.
const EPISODE_MERGE_COS: f64 = 0.90;
/// Companion bin-centered Pearson floor for episode-level merging so a skewed background centroid
/// never merges dissimilar voices.
const EPISODE_MERGE_BIN_COS: f64 = 0.85;
/// Temporal slack around a cut point when deduplicating segments jittered across the boundary.
const DEDUP_SLACK_MS: u32 = 3_000;
/// Minimum text similarity for a boundary duplicate match.
const DEDUP_TEXT_SIM: f64 = 0.65;

/// One overlapping inference window and its ownership bounds for boundary deduplication.
#[derive(Debug, Clone, PartialEq, Eq)]
struct WindowPlan {
  /// Sample range fed into MOSS (`16 kHz`).
  samples: Range<usize>,
  /// Left cut point in ms (`None` for the first window).
  cut_left_ms: Option<u32>,
  /// Right cut point in ms (`None` for the last window).
  cut_right_ms: Option<u32>,
}

/// Derived overlap and base-piece geometry for one outer window length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WindowGeometry {
  window_ms: u32,
  /// Maximum base piece duration before adding overlaps, in ms.
  base_ms: u32,
  /// Maximum base piece length before adding overlaps, in 16 kHz samples.
  base_max: usize,
  /// Overlap kept on each side of a cut, in 16 kHz samples (`HOP`-aligned).
  half: usize,
}

impl WindowGeometry {
  /// Computes overlap and base-piece bounds for `window_ms`, clamping the base duration to at
  /// least `min_base_ms` (`plan_windows` keeps `1_000`; `Stream` uses [`MIN_MS`]).
  fn new(window_ms: u32, min_base_ms: u32) -> Self {
    let overlap_ms = OVERLAP_MS.min(window_ms / 4);
    let base_ms = window_ms.saturating_sub(overlap_ms).max(min_base_ms);
    let half = ((overlap_ms as usize / 2) * 16 / HOP) * HOP;
    Self { window_ms, base_ms, base_max: base_ms as usize * 16, half }
  }

  fn window_samples(self) -> usize {
    self.window_ms as usize * 16
  }
}

/// Plans overlapping windows around the quiet cuts produced by [`crate::split`], keeping every
/// padded window within `window_ms` so encoder chunk counts stay aligned (4 at 120 s, 2 at 60 s,
/// 1 at 30 s).
fn plan_windows(pcm: &[f32], window_ms: u32) -> Vec<WindowPlan> {
  let geom = WindowGeometry::new(window_ms, 1_000);
  if pcm.len() <= geom.window_samples() {
    return vec![WindowPlan { samples: 0..pcm.len(), cut_left_ms: None, cut_right_ms: None }];
  }
  let base = crate::split(pcm, geom.base_ms);
  if base.len() <= 1 {
    return base
      .into_iter()
      .map(|samples| WindowPlan { samples, cut_left_ms: None, cut_right_ms: None })
      .collect();
  }

  let half = geom.half;
  let last = base.len() - 1;
  base
    .iter()
    .enumerate()
    .map(|(i, r)| {
      let start = if i == 0 { 0 } else { r.start.saturating_sub(half) };
      let end = if i == last { pcm.len() } else { (r.end + half).min(pcm.len()) };
      let cut_left_ms = (i > 0).then_some((r.start / 16) as u32);
      let cut_right_ms = (i < last).then_some((r.end / 16) as u32);
      WindowPlan { samples: start..end, cut_left_ms, cut_right_ms }
    })
    .collect()
}

/// The windows `buf` holds enough audio for, cutting one base piece after another from `lead`
/// samples into it (`base_start` is where the base piece starts in the whole audio, `first` for
/// the first window). Holds the first cut until `buf` exceeds `window_samples` so audio fitting
/// inside one outer window stays one pass.
#[allow(clippy::too_many_arguments)]
fn cut_ready_len(
  len: usize,
  cut_one: impl Fn(usize) -> Option<usize>,
  lead: usize,
  base_max: usize,
  half: usize,
  window_samples: usize,
  base_start: usize,
  first: bool,
) -> Vec<WindowPlan> {
  if first && len <= window_samples {
    return Vec::new();
  }
  let mut plans = Vec::new();
  let (mut lead, mut base, mut first) = (lead, base_start, first);
  // Enough for the cut to be unclamped and for its right overlap to be in the buffer.
  let need = base_max + MIN_TAIL.max(half);
  while len - lead >= need {
    let cut = cut_one(lead).expect("the buffer is past the base window");
    plans.push(WindowPlan {
      samples: (lead).saturating_sub(half)..lead + cut + half,
      cut_left_ms: (!first).then_some((base / 16) as u32),
      cut_right_ms: Some(((base + cut) / 16) as u32),
    });
    first = false;
    lead += cut;
    base += cut;
  }
  plans
}

fn cut_ready(
  buf: &[f32],
  lead: usize,
  base_max: usize,
  half: usize,
  window_samples: usize,
  base_start: usize,
  first: bool,
) -> Vec<WindowPlan> {
  cut_ready_len(
    buf.len(),
    |l| crate::split::cut_one(&buf[l..], (base_max / 16) as u32),
    lead,
    base_max,
    half,
    window_samples,
    base_start,
    first,
  )
}

fn cut_ready_buf(
  buf: &SampleBuf,
  lead: usize,
  base_max: usize,
  half: usize,
  window_samples: usize,
  base_start: usize,
  first: bool,
) -> Vec<WindowPlan> {
  match buf {
    SampleBuf::Empty => Vec::new(),
    SampleBuf::F32(v) => cut_ready(v, lead, base_max, half, window_samples, base_start, first),
    SampleBuf::I16(v) => cut_ready_len(
      v.len(),
      |l| crate::split::cut_one_i16(&v[l..], (base_max / 16) as u32),
      lead,
      base_max,
      half,
      window_samples,
      base_start,
      first,
    ),
  }
}

/// The windows left when `buf` ends, planned from `lead`/`base_start` as [`plan_windows`] would
/// from here on.
fn cut_rest_ranges(
  buf_len: usize,
  ranges: Vec<Range<usize>>,
  lead: usize,
  half: usize,
  base_start: usize,
  first: bool,
) -> Vec<WindowPlan> {
  let last = ranges.len() - 1;
  ranges
    .iter()
    .enumerate()
    .map(|(i, r)| WindowPlan {
      samples: (lead + r.start).saturating_sub(half)..match i == last {
        true => buf_len,
        false => (lead + r.end + half).min(buf_len),
      },
      cut_left_ms: (!(first && i == 0)).then_some(((base_start + r.start) / 16) as u32),
      cut_right_ms: (i < last).then_some(((base_start + r.end) / 16) as u32),
    })
    .collect()
}

fn cut_rest(
  buf: &[f32],
  lead: usize,
  base_max: usize,
  half: usize,
  base_start: usize,
  first: bool,
) -> Vec<WindowPlan> {
  let ranges = crate::split(&buf[lead..], (base_max / 16) as u32);
  cut_rest_ranges(buf.len(), ranges, lead, half, base_start, first)
}

fn cut_rest_buf(
  buf: &SampleBuf,
  lead: usize,
  base_max: usize,
  half: usize,
  base_start: usize,
  first: bool,
) -> Vec<WindowPlan> {
  match buf {
    SampleBuf::Empty => cut_rest(&[], lead, base_max, half, base_start, first),
    SampleBuf::F32(v) => cut_rest(v, lead, base_max, half, base_start, first),
    SampleBuf::I16(v) => {
      let ranges = crate::split::split_i16(&v[lead..], (base_max / 16) as u32);
      cut_rest_ranges(v.len(), ranges, lead, half, base_start, first)
    }
  }
}

/// Cap the rolling host sample buffer at one wave of base pieces plus one outer window of
/// overlap so long uploads flush continuously instead of accumulating the entire recording
/// before inference. (Non-streaming `transcribe_long` already owns `pcm` and still queues
/// `batch * 8` windows per continuous wave.)
fn stream_batch_cap(target_lanes: usize, base_max: usize, window_samples: usize) -> usize {
  let one_wave = target_lanes.saturating_mul(base_max).saturating_add(window_samples);
  (2 * super::WINDOW_MS as usize * 16).max(window_samples).max(one_wave)
}

/// Whether a rolling stream blocks on a wave now: one full batch of ready windows, or the buffer
/// at its cap (so memory stays bounded when cuts lag or lanes are wide).
fn stream_ready_to_run(
  ready: usize,
  buf_len: usize,
  target_lanes: usize,
  batch_cap: usize,
) -> bool {
  ready >= target_lanes || buf_len >= batch_cap
}

/// Extends `buf` with `samples`, capping geometric growth at `limit` so the rolling buffer never
/// doubles past one wave right before draining.
fn extend_stream_buf(buf: &mut Vec<f32>, samples: &[f32], limit: usize) {
  let need = buf.len().saturating_add(samples.len());
  if need > buf.capacity() {
    let grow = buf.capacity().max(65_536).saturating_mul(2).min(limit).max(need);
    buf.reserve_exact(grow - buf.len());
  }
  buf.extend_from_slice(samples);
}

fn extend_stream_buf_i16(buf: &mut Vec<i16>, samples: &[i16], limit: usize) {
  let need = buf.len().saturating_add(samples.len());
  if need > buf.capacity() {
    let grow = buf.capacity().max(65_536).saturating_mul(2).min(limit).max(need);
    buf.reserve_exact(grow - buf.len());
  }
  buf.extend_from_slice(samples);
}

/// Hands `samples` to `buf` without copying when `buf` is empty and `samples` is at least as large
/// as the capacity `buf` keeps: the producer's buffer moves in. A pre-sized buffer survives,
/// because a smaller `samples` is copied into it instead of replacing it.
#[cfg(test)]
fn handoff_samples(buf: &mut Vec<f32>, samples: Vec<f32>) {
  if buf.is_empty() && samples.capacity() >= buf.capacity() {
    *buf = samples;
  } else {
    buf.extend_from_slice(&samples);
  }
}

/// Running mean of 80-bin (or `mels`-bin) log-mel frames for one speaker.
#[derive(Debug, Clone)]
struct MelProfile {
  sum: Vec<f64>,
  frames: usize,
}

impl MelProfile {
  fn new(mels: usize) -> Self {
    Self { sum: vec![0.0; mels], frames: 0 }
  }

  fn add_frame(&mut self, frame: &[f32]) {
    for (s, &v) in self.sum.iter_mut().zip(frame) {
      *s += v as f64;
    }
    self.frames += 1;
  }

  fn merge(&mut self, other: &Self) {
    if other.frames == 0 {
      return;
    }
    for (s, &o) in self.sum.iter_mut().zip(&other.sum) {
      *s += o;
    }
    self.frames += other.frames;
  }

  fn mean(&self) -> Vec<f64> {
    if self.frames == 0 {
      return vec![0.0; self.sum.len()];
    }
    let inv = 1.0 / self.frames as f64;
    self.sum.iter().map(|&s| s * inv).collect()
  }
}

/// Builds disjoint sorted non-empty frame runs `(start, end, sole_speaker)` where `sole_speaker`
/// is `Some(spk)` when exactly `spk` covers every frame in `start..end`, and `None` when two or
/// more distinct speakers cover it. Frames outside all runs are uncovered by any segment.
///
/// Matches the frame-level overlap predicate `other.start_ms <= f * 10 && f * 10 < other.end_ms`,
/// which holds for `f` in `other.start_ms.div_ceil(10)..other.end_ms.div_ceil(10)`.
fn speaker_frame_runs(
  segments: &[Segment<LocalSpeaker>],
  total_frames: usize,
) -> Vec<(usize, usize, Option<LocalSpeaker>)> {
  let mut events: Vec<(usize, bool, LocalSpeaker)> = Vec::with_capacity(segments.len() * 2);
  for seg in segments {
    if seg.end_ms <= seg.start_ms {
      continue;
    }
    let o0 = (seg.start_ms.div_ceil(10) as usize).min(total_frames);
    let o1 = (seg.end_ms.div_ceil(10) as usize).min(total_frames);
    if o0 < o1 {
      events.push((o0, true, seg.speaker));
      events.push((o1, false, seg.speaker));
    }
  }
  events.sort_unstable_by_key(|&(f, is_start, _)| (f, is_start));

  let mut runs: Vec<(usize, usize, Option<LocalSpeaker>)> = Vec::new();
  let mut active: HashMap<LocalSpeaker, usize> = HashMap::new();
  let mut i = 0;
  let mut prev_f = 0;
  while i < events.len() {
    let f = events[i].0;
    if f > prev_f && !active.is_empty() {
      let owner = (active.len() == 1).then(|| *active.keys().next().unwrap());
      if let Some(last) = runs.last_mut()
        && last.1 == prev_f
        && last.2 == owner
      {
        last.1 = f;
      } else {
        runs.push((prev_f, f, owner));
      }
    }
    while i < events.len() && events[i].0 == f {
      let (_, is_start, spk) = events[i];
      if is_start {
        *active.entry(spk).or_insert(0) += 1;
      } else if let Some(c) = active.get_mut(&spk) {
        *c -= 1;
        if *c == 0 {
          active.remove(&spk);
        }
      }
      i += 1;
    }
    prev_f = f;
  }
  runs
}

/// Builds per-local-speaker mel profiles over non-overlapping frames of one window, plus the
/// overall speech mean mel vector of the window.
fn window_mel_profiles(
  segments: &[Segment<LocalSpeaker>],
  mel_all: &[f32],
  mel_frames_per_chunk: usize,
  mels: usize,
) -> (HashMap<LocalSpeaker, MelProfile>, MelProfile) {
  let mut profiles: HashMap<LocalSpeaker, MelProfile> = HashMap::new();
  let mut speech_mean = MelProfile::new(mels);
  if mels == 0 || mel_all.is_empty() || segments.is_empty() {
    return (profiles, speech_mean);
  }
  let total_frames = mel_all.len() / mels;
  let runs = speaker_frame_runs(segments, total_frames);
  let mut add_range = |prof: &mut MelProfile, lo: usize, hi: usize| {
    if lo >= hi {
      return;
    }
    // `mel_all` stores consecutive chunks of `mel_frames_per_chunk` frames each, so frame `f`
    // starts at `f * mels`.
    assert!(mel_frames_per_chunk > 0);
    for f in lo..hi {
      let off = f * mels;
      let frame = &mel_all[off..off + mels];
      prof.add_frame(frame);
      speech_mean.add_frame(frame);
    }
  };

  for seg in segments {
    if seg.end_ms <= seg.start_ms {
      continue;
    }
    let mut f = (seg.start_ms as usize / 10).min(total_frames);
    let f1 = (seg.end_ms as usize / 10).min(total_frames);
    let prof = profiles.entry(seg.speaker).or_insert_with(|| MelProfile::new(mels));
    let mut r = runs.partition_point(|run| run.1 <= f);
    while f < f1 {
      if r >= runs.len() {
        add_range(prof, f, f1);
        break;
      }
      let (r_start, r_end, owner) = runs[r];
      if r_start >= f1 {
        add_range(prof, f, f1);
        break;
      }
      if f < r_start {
        add_range(prof, f, r_start);
        f = r_start;
      }
      let hi = r_end.min(f1);
      if owner == Some(seg.speaker) {
        add_range(prof, f, hi);
      }
      f = hi;
      if r_end <= f {
        r += 1;
      }
    }
  }
  (profiles, speech_mean)
}

/// One window's compact mel profiles (per-local-speaker and overall speech mean) for cross-window
/// speaker stitching, computed before its mel frames are dropped.
pub(super) struct WindowProfiles {
  local: HashMap<LocalSpeaker, MelProfile>,
  speech: MelProfile,
}

impl WindowProfiles {
  /// Empty profiles for a silent or speech-free window with `mels` mel bins.
  pub(super) fn empty(mels: usize) -> Self {
    Self { local: HashMap::new(), speech: MelProfile::new(mels) }
  }

  /// Computes per-local-speaker profiles and the overall speech mean of `segments` from a
  /// window's chunk-stacked log-mel frames (`mel_frames_per_chunk` frames of `mels` bins each).
  pub(super) fn compute(
    segments: &[Segment<LocalSpeaker>],
    mel_all: &[f32],
    mel_frames_per_chunk: usize,
    mels: usize,
  ) -> Self {
    let (local, speech) = window_mel_profiles(segments, mel_all, mel_frames_per_chunk, mels);
    Self { local, speech }
  }

  /// Accumulates per-local-speaker profiles and speech mean chunk-by-chunk so only a single 30 s
  /// mel chunk (`mel_frames_per_chunk * mels` floats, ~960 KiB) is ever live in host RAM.
  pub(super) fn compute_chunked(
    segments: &[Segment<LocalSpeaker>],
    chunks: usize,
    mel_frames_per_chunk: usize,
    mels: usize,
    mut fill_chunk: impl FnMut(usize, &mut [f32]),
  ) -> Self {
    let mut profiles: HashMap<LocalSpeaker, MelProfile> = HashMap::new();
    let mut speech_mean = MelProfile::new(mels);
    if mels == 0 || chunks == 0 || mel_frames_per_chunk == 0 || segments.is_empty() {
      return Self { local: profiles, speech: speech_mean };
    }
    let total_frames = chunks * mel_frames_per_chunk;
    let runs = speaker_frame_runs(segments, total_frames);
    let mut chunk_buf = vec![0.0f32; mel_frames_per_chunk * mels];
    for ci in 0..chunks {
      let c_lo = ci * mel_frames_per_chunk;
      let c_hi = c_lo + mel_frames_per_chunk;
      let needed = segments.iter().any(|seg| {
        if seg.end_ms <= seg.start_ms {
          return false;
        }
        let s_lo = (seg.start_ms as usize / 10).min(total_frames);
        let s_hi = (seg.end_ms as usize / 10).min(total_frames);
        s_lo < c_hi && s_hi > c_lo
      });
      if !needed {
        continue;
      }
      fill_chunk(ci, &mut chunk_buf);
      let mut add_range = |prof: &mut MelProfile, lo: usize, hi: usize| {
        let a = lo.max(c_lo);
        let b = hi.min(c_hi);
        for f in a..b {
          let off = (f - c_lo) * mels;
          let frame = &chunk_buf[off..off + mels];
          prof.add_frame(frame);
          speech_mean.add_frame(frame);
        }
      };
      for seg in segments {
        if seg.end_ms <= seg.start_ms {
          continue;
        }
        let mut f = (seg.start_ms as usize / 10).min(total_frames);
        let f1 = (seg.end_ms as usize / 10).min(total_frames);
        if f >= c_hi || f1 <= c_lo {
          continue;
        }
        let prof = profiles.entry(seg.speaker).or_insert_with(|| MelProfile::new(mels));
        let mut r = runs.partition_point(|run| run.1 <= f);
        while f < f1 {
          if r >= runs.len() {
            add_range(prof, f, f1);
            break;
          }
          let (r_start, r_end, owner) = runs[r];
          if r_start >= f1 {
            add_range(prof, f, f1);
            break;
          }
          if f < r_start {
            add_range(prof, f, r_start);
            f = r_start;
          }
          let hi = r_end.min(f1);
          if owner == Some(seg.speaker) {
            add_range(prof, f, hi);
          }
          f = hi;
          if r_end <= f {
            r += 1;
          }
        }
      }
    }
    Self { local: profiles, speech: speech_mean }
  }

  fn into_parts(self) -> (HashMap<LocalSpeaker, MelProfile>, MelProfile) {
    (self.local, self.speech)
  }
}

/// Cosine similarity between two zero-meaned mel centroids `(a - bg)` and `(b - bg)`.
fn centered_cosine(a: &[f64], b: &[f64], bg: &[f64]) -> f64 {
  let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
  for ((&av, &bv), &gv) in a.iter().zip(b).zip(bg) {
    let da = av - gv;
    let db = bv - gv;
    dot += da * db;
    na += da * da;
    nb += db * db;
  }
  if na <= 1e-12 || nb <= 1e-12 {
    return 0.0;
  }
  dot / (na.sqrt() * nb.sqrt())
}

/// Pearson correlation across mel bins (mean-centered per vector), used when only one stored
/// speaker exists so `gp - bg` is degenerate.
fn bin_centered_cosine(a: &[f64], b: &[f64]) -> f64 {
  if a.is_empty() || a.len() != b.len() {
    return 0.0;
  }
  let ma = a.iter().sum::<f64>() / a.len() as f64;
  let mb = b.iter().sum::<f64>() / b.len() as f64;
  let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
  for (&av, &bv) in a.iter().zip(b) {
    let da = av - ma;
    let db = bv - mb;
    dot += da * db;
    na += da * da;
    nb += db * db;
  }
  if na <= 1e-12 || nb <= 1e-12 {
    return 0.0;
  }
  dot / (na.sqrt() * nb.sqrt())
}

fn centered_norm_sq(a: &[f64], bg: &[f64]) -> f64 {
  a.iter().zip(bg).map(|(&av, &gv)| (av - gv) * (av - gv)).sum()
}

/// Reusable token buffers for [`text_similarity_with`].
#[derive(Default)]
struct TextSimScratch {
  buf: String,
  spans: Vec<(usize, usize)>,
  tok: String,
}

fn for_each_ascii_token<'a>(s: &'a str, mut emit: impl FnMut(&'a str)) {
  let bytes = s.as_bytes();
  let mut i = 0;
  while i < bytes.len() {
    while i < bytes.len() && !bytes[i].is_ascii_alphanumeric() {
      i += 1;
    }
    if i >= bytes.len() {
      break;
    }
    let start = i;
    while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
      i += 1;
    }
    emit(&s[start..i]);
  }
}

/// Yields normalized alphanumeric word tokens and CJK (`>= U+3000`) character tokens from `s`,
/// using a zero-copy ASCII fast path and reusing `tok` when case folding or Unicode handling is
/// needed.
fn for_each_token(s: &str, tok: &mut String, mut emit: impl FnMut(&str)) {
  if s.is_ascii() {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
      while i < bytes.len() && !bytes[i].is_ascii_alphanumeric() {
        i += 1;
      }
      if i >= bytes.len() {
        break;
      }
      let start = i;
      let mut has_upper = false;
      while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
        has_upper |= bytes[i].is_ascii_uppercase();
        i += 1;
      }
      if has_upper {
        tok.clear();
        tok.extend(bytes[start..i].iter().map(|b| b.to_ascii_lowercase() as char));
        emit(tok.as_str());
      } else {
        emit(&s[start..i]);
      }
    }
    return;
  }
  tok.clear();
  let mut cjk = [0u8; 4];
  for ch in s.chars() {
    if ch.is_alphanumeric() {
      if ch as u32 >= 0x3000 {
        if !tok.is_empty() {
          emit(tok.as_str());
          tok.clear();
        }
        emit(ch.encode_utf8(&mut cjk));
      } else if ch.is_ascii() {
        tok.push(ch.to_ascii_lowercase());
      } else {
        for lc in ch.to_lowercase() {
          tok.push(lc);
        }
      }
    } else if !tok.is_empty() {
      emit(tok.as_str());
      tok.clear();
    }
  }
  if !tok.is_empty() {
    emit(tok.as_str());
    tok.clear();
  }
}

/// Normalized word/character overlap similarity in `[0.0, 1.0]` for boundary matching & dedup.
fn text_similarity(a: &str, b: &str) -> f64 {
  text_similarity_with(a, b, &mut TextSimScratch::default())
}

fn text_similarity_with(a: &str, b: &str, scratch: &mut TextSimScratch) -> f64 {
  if a.is_empty() || b.is_empty() {
    return 0.0;
  }
  let (a, b) = if a.len() <= b.len() { (a, b) } else { (b, a) };

  let (na, nb, common) = if !a.bytes().any(|byte| !byte.is_ascii() || byte.is_ascii_uppercase()) {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let mut na = 0usize;
    for_each_ascii_token(a, |t| {
      na += 1;
      *counts.entry(t).or_insert(0) += 1;
    });
    if na == 0 {
      return 0.0;
    }
    let mut nb = 0usize;
    let mut common = 0usize;
    for_each_token(b, &mut scratch.tok, |t| {
      nb += 1;
      if let Some(c) = counts.get_mut(t)
        && *c > 0
      {
        *c -= 1;
        common += 1;
      }
    });
    (na, nb, common)
  } else {
    scratch.buf.clear();
    scratch.spans.clear();
    for_each_token(a, &mut scratch.tok, |t| {
      let st = scratch.buf.len();
      scratch.buf.push_str(t);
      scratch.spans.push((st, scratch.buf.len()));
    });
    let na = scratch.spans.len();
    if na == 0 {
      return 0.0;
    }
    let mut counts: HashMap<&str, usize> = HashMap::with_capacity(na);
    for &(st, en) in &scratch.spans {
      *counts.entry(&scratch.buf[st..en]).or_insert(0) += 1;
    }
    let mut nb = 0usize;
    let mut common = 0usize;
    for_each_token(b, &mut scratch.tok, |t| {
      nb += 1;
      if let Some(c) = counts.get_mut(t)
        && *c > 0
      {
        *c -= 1;
        common += 1;
      }
    });
    (na, nb, common)
  };
  if nb == 0 {
    return 0.0;
  }
  (2 * common) as f64 / (na + nb) as f64
}

/// Tracks global 1-based speaker IDs across windows using overlap alignment and mel centroids.
struct SpeakerTracker {
  mels: usize,
  /// Indexed by `global_id - 1`.
  profiles: Vec<MelProfile>,
  global_speech: MelProfile,
}

impl SpeakerTracker {
  fn new(mels: usize) -> Self {
    Self { mels, profiles: Vec::new(), global_speech: MelProfile::new(mels) }
  }

  /// Reconciles local speaker IDs of a window into global 1-based [`GlobalSpeaker`]s and updates
  /// running mel centroids.
  fn reconcile(
    &mut self,
    prev_global: &[Segment<GlobalSpeaker>],
    cur_local: &[Segment<LocalSpeaker>],
    local_profiles: &HashMap<LocalSpeaker, MelProfile>,
    window_speech: &MelProfile,
    overlap_range: Option<(u32, u32)>,
  ) -> HashMap<LocalSpeaker, GlobalSpeaker> {
    let mut local_speakers: Vec<LocalSpeaker> = Vec::new();
    for seg in cur_local {
      if !local_speakers.contains(&seg.speaker) {
        local_speakers.push(seg.speaker);
      }
    }

    let mut mapping: HashMap<LocalSpeaker, GlobalSpeaker> = HashMap::new();
    let mut used_globals: HashSet<GlobalSpeaker> = HashSet::new();

    // Pass 1: overlap temporal + text similarity alignment.
    if let Some((ov_start, ov_end)) = overlap_range {
      let mut pair_scores: HashMap<(GlobalSpeaker, LocalSpeaker), f64> = HashMap::new();
      let mut sim_scratch = TextSimScratch::default();
      for a in prev_global {
        if a.end_ms <= ov_start || a.start_ms >= ov_end {
          continue;
        }
        for b in cur_local {
          if b.end_ms <= ov_start || b.start_ms >= ov_end {
            continue;
          }
          let ov = a.end_ms.min(b.end_ms).saturating_sub(a.start_ms.max(b.start_ms));
          if ov == 0 {
            continue;
          }
          let sim = text_similarity_with(&a.text, &b.text, &mut sim_scratch);
          let weight = ov as f64 * (0.25 + 0.75 * sim);
          *pair_scores.entry((a.speaker, b.speaker)).or_insert(0.0) += weight;
        }
      }
      let mut ranked: Vec<((GlobalSpeaker, LocalSpeaker), f64)> = pair_scores.into_iter().collect();
      ranked.sort_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| (a.0.0.0, a.0.1.0).cmp(&(b.0.0.0, b.0.1.0)))
      });
      for ((g_spk, l_spk), score) in ranked {
        if score < MIN_OVERLAP_SCORE {
          break;
        }
        if !mapping.contains_key(&l_spk) && !used_globals.contains(&g_spk) {
          mapping.insert(l_spk, g_spk);
          used_globals.insert(g_spk);
        }
      }
    }

    // Pass 2: conservative mel-centroid fallback for speakers returning after a gap.
    if self.global_speech.frames >= MIN_PROFILE_FRAMES && !self.profiles.is_empty() {
      let bg = self.global_speech.mean();
      let means: Vec<Option<Vec<f64>>> = self
        .profiles
        .iter()
        .map(|gp| (gp.frames >= MIN_PROFILE_FRAMES).then(|| gp.mean()))
        .collect();
      let active: Vec<(usize, &[f64])> =
        means.iter().enumerate().filter_map(|(i, m)| m.as_deref().map(|v| (i, v))).collect();
      let bg_var: f64 = {
        let m = bg.iter().sum::<f64>() / bg.len().max(1) as f64;
        bg.iter().map(|&v| (v - m) * (v - m)).sum()
      };
      let single_degenerate = match active.as_slice() {
        [] => false,
        [(_, gm)] => centered_norm_sq(gm, &bg) <= 0.05 * bg_var.max(1e-6),
        _ => active.iter().all(|&(_, a)| {
          active.iter().all(|&(_, b)| bin_centered_cosine(a, b) >= SAME_CLUSTER_COS)
        }),
      };
      let min_cos = if single_degenerate { MIN_SINGLE_COS } else { MIN_PROFILE_COS };
      let mut candidates: Vec<(f64, GlobalSpeaker, LocalSpeaker)> = Vec::new();
      for &l_spk in &local_speakers {
        if mapping.contains_key(&l_spk) {
          continue;
        }
        let Some(lp) = local_profiles.get(&l_spk) else {
          continue;
        };
        if lp.frames < MIN_PROFILE_FRAMES {
          continue;
        }
        let lm = lp.mean();
        let mut scored: Vec<(usize, f64)> = Vec::new();
        for &(idx, gm) in &active {
          let g_spk = GlobalSpeaker::from_index(idx);
          if used_globals.contains(&g_spk) {
            continue;
          }
          let cos = if single_degenerate {
            bin_centered_cosine(&lm, gm)
          } else {
            centered_cosine(&lm, gm, &bg)
          };
          scored.push((idx, cos));
        }
        let Some(&(best_idx, best_cos)) =
          scored.iter().max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        else {
          continue;
        };
        if best_cos < min_cos {
          continue;
        }
        let best_mean = means[best_idx].as_deref().unwrap();
        // Consolidate onto the earliest canonical global ID within the same voice cluster using
        // `bin_centered_cosine` so a 2-way split defining `bg` never collapses to -1.0.
        let (chosen_idx, chosen_cos) = scored
          .iter()
          .copied()
          .filter(|&(idx, cos)| {
            cos >= best_cos - CLUSTER_TIE_SLACK
              && (idx == best_idx
                || bin_centered_cosine(best_mean, means[idx].as_deref().unwrap())
                  >= SAME_CLUSTER_COS)
          })
          .min_by_key(|&(idx, _)| idx)
          .unwrap_or((best_idx, best_cos));
        let chosen_mean = means[chosen_idx].as_deref().unwrap();
        let second_distinct = scored
          .iter()
          .filter(|&&(idx, _)| {
            idx != chosen_idx
              && bin_centered_cosine(chosen_mean, means[idx].as_deref().unwrap()) < SAME_CLUSTER_COS
          })
          .map(|&(_, cos)| cos)
          .fold(f64::NEG_INFINITY, f64::max);
        let margin_ok = second_distinct == f64::NEG_INFINITY
          || chosen_cos - second_distinct >= MIN_PROFILE_MARGIN;
        if chosen_cos >= min_cos && margin_ok {
          candidates.push((chosen_cos, GlobalSpeaker::from_index(chosen_idx), l_spk));
        }
      }
      candidates
        .sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| (a.1.0, a.2.0).cmp(&(b.1.0, b.2.0))));
      for (_cos, g_spk, l_spk) in candidates {
        if !mapping.contains_key(&l_spk) && !used_globals.contains(&g_spk) {
          mapping.insert(l_spk, g_spk);
          used_globals.insert(g_spk);
        }
      }
    }

    // Pass 3: assign fresh global IDs to remaining local speakers.
    for l_spk in local_speakers {
      if let std::collections::hash_map::Entry::Vacant(e) = mapping.entry(l_spk) {
        let next = GlobalSpeaker::from_index(self.profiles.len());
        self.profiles.push(MelProfile::new(self.mels));
        e.insert(next);
      }
    }

    // Update running speaker profiles and global speech centroid.
    self.global_speech.merge(window_speech);
    for (l_spk, &g_spk) in &mapping {
      if let Some(lp) = local_profiles.get(l_spk)
        && let Some(idx) = g_spk.index()
        && let Some(gp) = self.profiles.get_mut(idx)
      {
        gp.merge(lp);
      }
    }

    mapping
  }

  /// Computes a conservative episode-level relabel map (`0`-based speaker index -> merged
  /// `0`-based index) using complete-linkage agglomerative clustering over accumulated mel
  /// profiles. Only profiles with at least [`MIN_PROFILE_FRAMES`] non-overlapping frames may
  /// merge; short profiles keep their own identity until a neural speaker embedder is used.
  fn episode_merge_map(&self) -> Vec<u32> {
    let n = self.profiles.len();
    if n <= 1 || self.global_speech.frames < MIN_PROFILE_FRAMES {
      return (0..n as u32).collect();
    }

    let bg = self.global_speech.mean();
    let means: Vec<Option<Vec<f64>>> =
      self.profiles.iter().map(|p| (p.frames >= MIN_PROFILE_FRAMES).then(|| p.mean())).collect();
    let active: Vec<bool> = means.iter().map(Option::is_some).collect();
    if active.iter().filter(|&&a| a).count() <= 1 {
      return (0..n as u32).collect();
    }

    // Complete-linkage matrix: `Some(min_cc)` when every pair across two clusters clears both
    // thresholds, else `None`. Updating `pair[a, c]` to `min(pair[a, c], pair[b, c])` keeps each
    // merge exact without recomputing profile means.
    let mut pair: Vec<Option<f64>> = vec![None; n * n];
    for i in 0..n {
      let Some(mi) = means[i].as_deref() else { continue };
      for j in (i + 1)..n {
        let Some(mj) = means[j].as_deref() else { continue };
        let cc = centered_cosine(mi, mj, &bg);
        let bc = bin_centered_cosine(mi, mj);
        if cc >= EPISODE_MERGE_COS && bc >= EPISODE_MERGE_BIN_COS {
          pair[i * n + j] = Some(cc);
          pair[j * n + i] = Some(cc);
        }
      }
    }

    crate::speakers::agglomerate(
      n,
      active,
      pair,
      |_, _, _, min_cc| Some(min_cc),
      |ac, bc| match (ac, bc) {
        (Some(x), Some(y)) => Some(x.min(y)),
        _ => None,
      },
    )
  }
}

/// Filters `cur_global` to the segments owned by this window (`cut_left_ms..cut_right_ms` by
/// midpoint), holding back segments that straddle `cut_right_ms` so opposite-direction jitter
/// across a boundary never drops an utterance predicted in both windows.
///
/// Returns `(kept, deferred_for_next)`.
fn select_kept_segments(
  cur_global: &[Segment<GlobalSpeaker>],
  emitted_prev: &[Segment<GlobalSpeaker>],
  deferred_prev: &[Segment<GlobalSpeaker>],
  cut_left_ms: Option<u32>,
  cut_right_ms: Option<u32>,
) -> (Vec<Segment<GlobalSpeaker>>, Vec<Segment<GlobalSpeaker>>) {
  let mut kept = Vec::new();
  let mut deferred = Vec::new();

  for seg in cur_global {
    let mid = seg.start_ms / 2 + seg.end_ms / 2;
    if cut_left_ms.is_some_and(|c| mid < c) {
      continue;
    }
    if let Some(cut) = cut_right_ms
      && mid >= cut
    {
      if seg.start_ms <= cut {
        deferred.push(seg.clone());
      }
      continue;
    }
    if let Some(cut) = cut_left_ms
      && seg.start_ms < cut.saturating_add(DEDUP_SLACK_MS)
      && is_boundary_duplicate(seg, emitted_prev)
    {
      continue;
    }
    kept.push(seg.clone());
  }

  // Rescue any segment held back from the previous window if the final retained set of this
  // window does not already cover it (missed or jittered back below `cut_left_ms`).
  for def in deferred_prev {
    if !kept.iter().any(|c| is_same_occurrence(c, def)) {
      kept.push(def.clone());
    }
  }
  kept.sort_by_key(|s| (s.start_ms, s.end_ms));
  (kept, deferred)
}

fn is_same_occurrence(a: &Segment<GlobalSpeaker>, b: &Segment<GlobalSpeaker>) -> bool {
  if a.speaker != b.speaker {
    return false;
  }
  let overlap = a.end_ms.min(b.end_ms).saturating_sub(a.start_ms.max(b.start_ms));
  if overlap == 0 {
    return false;
  }
  if !a.text.is_empty() && !b.text.is_empty() {
    text_similarity(&a.text, &b.text) >= DEDUP_TEXT_SIM
  } else {
    a.text.is_empty() && b.text.is_empty() && a.events == b.events
  }
}

fn is_boundary_duplicate(
  seg: &Segment<GlobalSpeaker>,
  emitted_prev: &[Segment<GlobalSpeaker>],
) -> bool {
  emitted_prev.iter().any(|prev| is_same_occurrence(seg, prev))
}

/// Drops any trailing prefix of `cur` that duplicates the tail of `prev` (case-insensitive word
/// match) so untimed plain-text fallbacks from overlapping windows avoid repeating boundary words.
fn dedup_plain_overlap(prev: &str, cur: &str) -> String {
  let prev_words: Vec<&str> = prev.split_whitespace().collect();
  let cur_words: Vec<&str> = cur.split_whitespace().collect();
  let max_k = prev_words.len().min(cur_words.len());
  for k in (1..=max_k).rev() {
    let matches = prev_words[prev_words.len() - k..]
      .iter()
      .zip(&cur_words[..k])
      .all(|(a, b)| a.eq_ignore_ascii_case(b));
    if matches {
      return cur_words[k..].join(" ");
    }
  }
  cur.to_string()
}

/// Appends unstructured fallback text to `piece` as an unattributed [`Utterance`] spanning
/// `start_ms..end_ms` with an empty token range, keeping subtitles and structured outputs from
/// dropping it without inventing word timestamps or fake speaker IDs.
pub(super) fn append_fallback(piece: &mut Transcript, text: &str, start_ms: u32, end_ms: u32) {
  if !piece.text.is_empty() {
    piece.text.push(' ');
  }
  piece.text.push_str(text);
  let tok = piece.tokens.len();
  piece.utterances.push(Utterance {
    speaker: None,
    start_ms,
    end_ms: end_ms.max(start_ms),
    text: text.to_string(),
    tokens: tok..tok,
  });
}

/// Builds a window's [`Transcript`] from its retained segments, falling back to `raw` over
/// `start_ms..end_ms` when parsing yielded zero segments.
fn finish_window_transcript(
  kept: &[Segment<GlobalSpeaker>],
  global_segs_empty: bool,
  raw: &str,
  last_fallback: &mut Option<String>,
  lang: Option<String>,
  start_ms: u32,
  end_ms: u32,
) -> Transcript {
  let mut piece_transcript = to_transcript(kept, lang);
  if global_segs_empty {
    let trimmed = raw.trim();
    if !trimmed.is_empty() && !super::is_unstructured_artifact(trimmed) {
      let text = match last_fallback.as_deref() {
        Some(prev) => dedup_plain_overlap(prev, trimmed),
        None => trimmed.to_string(),
      };
      if !text.is_empty() {
        append_fallback(&mut piece_transcript, &text, start_ms, end_ms);
      }
      *last_fallback = Some(trimmed.to_string());
    } else {
      *last_fallback = None;
    }
  } else {
    *last_fallback = None;
  }
  piece_transcript
}

/// Stably orders MOSS utterances (with aligned tokens and text) and acoustic events by
/// `(start_ms, end_ms)` so cross-window rescues or jittered timestamps never leave backward jumps.
fn sort_transcript(t: &mut Transcript) {
  let events_unsorted =
    t.events.windows(2).any(|w| (w[0].start_ms, w[0].end_ms) > (w[1].start_ms, w[1].end_ms));
  if events_unsorted {
    t.events.sort_by_key(|e| (e.start_ms, e.end_ms));
  }
  let utt_unsorted =
    t.utterances.windows(2).any(|w| (w[0].start_ms, w[0].end_ms) > (w[1].start_ms, w[1].end_ms));
  if !utt_unsorted {
    return;
  }
  let mut utterances = std::mem::take(&mut t.utterances);
  utterances.sort_by_key(|u| (u.start_ms, u.end_ms));
  let mut tok_slots: Vec<Option<crate::Token>> =
    std::mem::take(&mut t.tokens).into_iter().map(Some).collect();

  let mut rebuilt = Transcript {
    language: t.language.take(),
    events: std::mem::take(&mut t.events),
    ..Default::default()
  };
  rebuilt.text.reserve(t.text.len());
  rebuilt.tokens.reserve(tok_slots.len());
  rebuilt.utterances.reserve(utterances.len());
  for mut u in utterances {
    let mut tokens = Vec::new();
    if let Some(slice) = tok_slots.get_mut(u.tokens.clone()) {
      tokens.reserve_exact(slice.len());
      for slot in slice {
        if let Some(tok) = slot.take() {
          tokens.push(tok);
        }
      }
    }
    if let Some(first) = tokens.first_mut()
      && first.piece.len() == u.text.len() + 1
      && first.piece.starts_with(' ')
    {
      first.piece.remove(0);
    }
    u.tokens = 0..tokens.len();
    let part = Transcript {
      text: u.text.clone(),
      tokens,
      language: None,
      utterances: vec![u],
      events: Vec::new(),
    };
    crate::split::append(&mut rebuilt, part, true);
  }
  *t = rebuilt;
}

/// How a window's segments are placed onto the whole-audio timeline and reconciled with prior
/// windows inside [`Stitcher`].
/// Source audio available when [`Stitcher`] captures clean non-overlapping speaker spans.
enum PlacementAudio<'a> {
  F32(&'a [f32], usize),
  I16(&'a [i16], usize),
  Stored { store: &'a mut dyn _WaveStore, offset: u64, len: usize, pcm16: bool },
}

/// Where a reconciled window sits in the original recording.
enum Placement<'a> {
  /// Consecutive overlapping window spanning `win_start_ms..win_end_ms`, deduplicated around
  /// optional ownership cuts.
  Overlap {
    win_start_ms: u32,
    win_end_ms: u32,
    cut_left_ms: Option<u32>,
    cut_right_ms: Option<u32>,
    audio: Option<PlacementAudio<'a>>,
  },
  /// Disjoint VAD speech ranges mapped back into the original audio without overlap dedup or
  /// cross-piece fallback trimming.
  Pieces { ranges: &'a [Range<usize>] },
}

/// Cross-window state of MOSS long transcription, shared by overlapping batch/streaming windows
/// and disjoint VAD pieces: speaker tracking, boundary selection and the transcript built so far.
struct Stitcher {
  tracker: SpeakerTracker,
  prev_all_global: Vec<Segment<GlobalSpeaker>>,
  prev_emitted: Vec<Segment<GlobalSpeaker>>,
  prev_deferred: Vec<Segment<GlobalSpeaker>>,
  prev_win_end_ms: u32,
  last_fallback: Option<String>,
  out: Transcript,
  language: Option<String>,
  reservoir: Option<SpanReservoir>,
  io_error: Option<Error>,
}

impl Stitcher {
  fn new(mels: usize, language: Option<String>) -> Self {
    Self::with_reservoir(mels, language, false)
  }

  fn with_reservoir(mels: usize, language: Option<String>, capture_spans: bool) -> Self {
    Self {
      tracker: SpeakerTracker::new(mels),
      prev_all_global: Vec::new(),
      prev_emitted: Vec::new(),
      prev_deferred: Vec::new(),
      prev_win_end_ms: 0,
      last_fallback: None,
      out: Transcript { language: language.clone(), ..Default::default() },
      language,
      reservoir: capture_spans.then(SpanReservoir::new),
      io_error: None,
    }
  }

  fn take_io_error(&mut self) -> Result<()> {
    match self.io_error.take() {
      Some(e) => Err(e),
      None => Ok(()),
    }
  }

  /// Reconciles one window's raw output into its piece [`Transcript`] without appending it.
  fn window_piece(
    &mut self,
    placement: Placement<'_>,
    raw: String,
    raw_segs: Vec<Segment<LocalSpeaker>>,
    profiles: WindowProfiles,
  ) -> Transcript {
    let (local_profiles, win_speech) = profiles.into_parts();
    let (global_empty, piece_start_ms, piece_end_ms, use_last_fallback, pieces_kept) =
      match placement {
        Placement::Overlap { win_start_ms, win_end_ms, cut_left_ms, cut_right_ms, audio } => {
          let mut shifted = raw_segs;
          for seg in &mut shifted {
            seg.start_ms = seg.start_ms.saturating_add(win_start_ms);
            seg.end_ms = seg.end_ms.saturating_add(win_start_ms);
          }
          let overlap_range =
            (self.prev_win_end_ms > win_start_ms).then_some((win_start_ms, self.prev_win_end_ms));
          let mapping = self.tracker.reconcile(
            &self.prev_all_global,
            &shifted,
            &local_profiles,
            &win_speech,
            overlap_range,
          );
          let global_segs: Vec<Segment<GlobalSpeaker>> = shifted
            .into_iter()
            .map(|seg| {
              let g_spk = mapping[&seg.speaker];
              seg.map_speaker(|_| g_spk)
            })
            .collect();
          let (kept, next_deferred) = select_kept_segments(
            &global_segs,
            &self.prev_emitted,
            &self.prev_deferred,
            cut_left_ms,
            cut_right_ms,
          );
          self.prev_emitted = kept;
          if let (Some(reservoir), Some(audio)) = (self.reservoir.as_mut(), audio) {
            match audio {
              PlacementAudio::F32(buf, buf_start) => {
                capture_clean_window_spans(
                  reservoir,
                  &global_segs,
                  &self.prev_emitted,
                  buf,
                  buf_start,
                );
              }
              PlacementAudio::I16(buf, buf_start) => {
                capture_clean_window_spans_i16(
                  reservoir,
                  &global_segs,
                  &self.prev_emitted,
                  buf,
                  buf_start,
                );
              }
              PlacementAudio::Stored { store, offset, len, pcm16 } => {
                if let Err(e) = capture_clean_window_spans_stored(
                  reservoir,
                  &global_segs,
                  &self.prev_emitted,
                  store,
                  offset,
                  len,
                  pcm16,
                  win_start_ms,
                ) && self.io_error.is_none()
                {
                  self.io_error = Some(e);
                }
              }
            }
          }
          let global_empty = global_segs.is_empty();
          self.prev_all_global = global_segs;
          self.prev_deferred = next_deferred;
          self.prev_win_end_ms = win_end_ms;
          (global_empty, cut_left_ms.unwrap_or(0), win_end_ms, true, None)
        }
        Placement::Pieces { ranges } => {
          let start_ms = ranges.first().map_or(0, |r| (r.start / 16) as u32);
          let end_ms = ranges.last().map_or(start_ms, |r| (r.end / 16) as u32);
          let mapping = self.tracker.reconcile(&[], &raw_segs, &local_profiles, &win_speech, None);
          let global_segs: Vec<Segment<GlobalSpeaker>> = raw_segs
            .into_iter()
            .map(|seg| {
              let g_spk = mapping[&seg.speaker];
              let mut g = seg.map_speaker(|_| g_spk);
              (g.start_ms, g.end_ms) = crate::shift_span(g.start_ms, g.end_ms, ranges);
              g
            })
            .collect();
          let global_empty = global_segs.is_empty();
          (global_empty, start_ms, end_ms, false, Some(global_segs))
        }
      };
    let kept = pieces_kept.as_deref().unwrap_or(&self.prev_emitted);
    let mut no_prev = None;
    let last_fallback = if use_last_fallback { &mut self.last_fallback } else { &mut no_prev };
    finish_window_transcript(
      kept,
      global_empty,
      &raw,
      last_fallback,
      self.language.clone(),
      piece_start_ms,
      piece_end_ms,
    )
  }

  /// Reconciles one window's raw output into the running transcript according to `placement`,
  /// returning the piece's transcript.
  fn window(
    &mut self,
    placement: Placement<'_>,
    raw: String,
    raw_segs: Vec<Segment<LocalSpeaker>>,
    profiles: WindowProfiles,
  ) -> Transcript {
    let piece_transcript = self.window_piece(placement, raw, raw_segs, profiles);
    crate::split::append(&mut self.out, piece_transcript.clone(), true);
    piece_transcript
  }

  /// Reconciles one window's raw output directly into the running transcript, returning the
  /// number of tokens appended for that piece without cloning its [`Transcript`].
  fn window_count(
    &mut self,
    placement: Placement<'_>,
    raw: String,
    raw_segs: Vec<Segment<LocalSpeaker>>,
    profiles: WindowProfiles,
  ) -> usize {
    let piece_transcript = self.window_piece(placement, raw, raw_segs, profiles);
    let count = piece_transcript.tokens.len();
    crate::split::append(&mut self.out, piece_transcript, true);
    count
  }

  fn finish(self) -> Transcript {
    self.finish_with_reservoir().0
  }

  fn finish_with_reservoir(mut self) -> (Transcript, Option<SpanReservoir>) {
    sort_transcript(&mut self.out);
    let remap = self.tracker.episode_merge_map();
    match self.reservoir.as_mut() {
      Some(reservoir) => {
        let dense = apply_speaker_map_slice(&mut self.out.utterances, &mut self.out.events, &remap);
        reservoir.remap_and_merge(&remap, &dense);
      }
      None => apply_speaker_map(&mut self.out, &remap),
    }
    (self.out, self.reservoir)
  }
}

/// Inserts non-overlapping `kept` segment audio into `reservoir` from PCM16 samples without
/// expanding the whole window to `f32`.
fn capture_clean_window_spans_i16(
  reservoir: &mut SpanReservoir,
  global_segs: &[Segment<GlobalSpeaker>],
  kept: &[Segment<GlobalSpeaker>],
  buf: &[i16],
  buf_start: usize,
) {
  let buf_end = buf_start.saturating_add(buf.len());
  for seg in kept {
    let Some(spk) = seg.speaker.zero_based() else {
      continue;
    };
    if seg.end_ms <= seg.start_ms {
      continue;
    }
    let overlaps = global_segs
      .iter()
      .any(|o| o.speaker != seg.speaker && o.start_ms < seg.end_ms && seg.start_ms < o.end_ms);
    if overlaps {
      continue;
    }
    let a = (seg.start_ms as usize).saturating_mul(16);
    let b = (seg.end_ms as usize).saturating_mul(16);
    if a >= buf_start && b <= buf_end && b > a {
      reservoir.push_i16(spk, seg.start_ms, seg.end_ms, &buf[a - buf_start..b - buf_start]);
    }
  }
}

/// Inserts non-overlapping `kept` segment audio into `reservoir` by reading only the clean spans
/// from `store` (skipping silent/overlapping audio completely).
#[allow(clippy::too_many_arguments)]
fn capture_clean_window_spans_stored(
  reservoir: &mut SpanReservoir,
  global_segs: &[Segment<GlobalSpeaker>],
  kept: &[Segment<GlobalSpeaker>],
  store: &mut dyn _WaveStore,
  offset: u64,
  len: usize,
  pcm16: bool,
  win_start_ms: u32,
) -> Result<()> {
  let win_start = (win_start_ms as usize).saturating_mul(16);
  let win_end = win_start.saturating_add(len);
  let mut scratch_i16: Vec<i16> = Vec::new();
  let mut scratch_f32: Vec<f32> = Vec::new();
  for seg in kept {
    let Some(spk) = seg.speaker.zero_based() else {
      continue;
    };
    if seg.end_ms <= seg.start_ms {
      continue;
    }
    let overlaps = global_segs
      .iter()
      .any(|o| o.speaker != seg.speaker && o.start_ms < seg.end_ms && seg.start_ms < o.end_ms);
    if overlaps {
      continue;
    }
    let a = (seg.start_ms as usize).saturating_mul(16);
    let b = (seg.end_ms as usize).saturating_mul(16);
    if a >= win_start && b <= win_end && b > a {
      let rel = a - win_start;
      let orig_len = b - a;
      let count = orig_len.min(crate::redimnet::MAX_EMBED_SAMPLES);
      if pcm16 {
        scratch_i16.resize(count, 0);
        store.read_at(offset + (rel * 2) as u64, bytemuck::cast_slice_mut(&mut scratch_i16))?;
        reservoir.push_i16_with_orig_len(spk, seg.start_ms, seg.end_ms, orig_len, &scratch_i16);
      } else {
        scratch_f32.resize(count, 0.0);
        store.read_at(offset + (rel * 4) as u64, bytemuck::cast_slice_mut(&mut scratch_f32))?;
        reservoir.push_with_orig_len(spk, seg.start_ms, seg.end_ms, orig_len, &scratch_f32);
      }
    }
  }
  Ok(())
}

/// Inserts non-overlapping `kept` segment audio into `reservoir`, checking cross-speaker
/// overlaps against the full window's `global_segs` (including segments past `cut_right_ms`).
fn capture_clean_window_spans(
  reservoir: &mut SpanReservoir,
  global_segs: &[Segment<GlobalSpeaker>],
  kept: &[Segment<GlobalSpeaker>],
  buf: &[f32],
  buf_start: usize,
) {
  let buf_end = buf_start.saturating_add(buf.len());
  for seg in kept {
    let Some(spk) = seg.speaker.zero_based() else {
      continue;
    };
    if seg.end_ms <= seg.start_ms {
      continue;
    }
    let overlaps = global_segs
      .iter()
      .any(|o| o.speaker != seg.speaker && o.start_ms < seg.end_ms && seg.start_ms < o.end_ms);
    if overlaps {
      continue;
    }
    let a = (seg.start_ms as usize).saturating_mul(16);
    let b = (seg.end_ms as usize).saturating_mul(16);
    if a >= buf_start && b <= buf_end && b > a {
      reservoir.push(spk, seg.start_ms, seg.end_ms, &buf[a - buf_start..b - buf_start]);
    }
  }
}

/// Runs overlapping windowed MOSS inference with cross-window speaker stitching.
pub(super) fn transcribe_long(
  moss: &Moss,
  pcm: &[f32],
  window_ms: u32,
  language: Option<&str>,
  hotwords: &[String],
  mut on_piece: impl FnMut(Piece<'_>) -> ControlFlow<()>,
) -> Result<Transcript> {
  let windows = plan_windows(pcm, window_ms);
  let count = windows.len();
  let lang_owned = language.map(str::to_string);

  if count <= 1 {
    let transcript = moss.transcribe(pcm, language, hotwords)?;
    if count == 1
      && on_piece(Piece { index: 0, count: 1, start_ms: 0, transcript: &transcript }).is_break()
    {
      return Err(Error::Cancelled);
    }
    return Ok(transcript);
  }

  let mels = moss.cfg.audio.mel_bins;
  let mut stitch = Stitcher::new(mels, lang_owned);

  let mut index = 0;
  while index < count {
    let batch = moss.batch_limit(windows[index].samples.len(), language, hotwords);
    // Process up to `batch * 8` windows per continuous wave (8 sub-waves of `batch` concurrent
    // lanes; mel frames are computed lazily per active lane) so full episodes run in one wave
    // without mid-file lane drain tails.
    let end = (index + batch * 8).min(count);
    let slices: Vec<&[f32]> = windows[index..end].iter().map(|w| &pcm[w.samples.clone()]).collect();
    let results = moss.infer_windows(&slices, language, hotwords)?;
    for (offset, (raw, raw_segs, profiles)) in results.into_iter().enumerate() {
      let index = index + offset;
      let win = &windows[index];
      let win_start_ms = (win.samples.start / 16) as u32;
      let win_end_ms = (win.samples.end / 16) as u32;
      let piece_transcript = stitch.window(
        Placement::Overlap {
          win_start_ms,
          win_end_ms,
          cut_left_ms: win.cut_left_ms,
          cut_right_ms: win.cut_right_ms,
          audio: None,
        },
        raw,
        raw_segs,
        profiles,
      );
      let piece_start_ms = win.cut_left_ms.unwrap_or(0);
      if on_piece(Piece { index, count, start_ms: piece_start_ms, transcript: &piece_transcript })
        .is_break()
      {
        return Err(Error::Cancelled);
      }
    }
    index = end;
  }

  Ok(stitch.finish())
}

/// Window-length resolution state for a rolling [`Stream`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamWindow {
  /// On a batched GPU with no window asked for: hold the model's window until the audio passes
  /// [`super::WINDOW_MS`], then switch to [`super::GPU_LONG_WINDOW_MS`], as `transcribe_long`
  /// does.
  Undecided(WindowGeometry),
  /// Window length is fixed (explicitly requested or already switched to long-audio mode).
  Fixed(WindowGeometry),
}

impl StreamWindow {
  fn new(window_ms: u32, auto: bool) -> Self {
    let geom = WindowGeometry::new(window_ms, MIN_MS);
    if auto { Self::Undecided(geom) } else { Self::Fixed(geom) }
  }

  fn geom(self) -> WindowGeometry {
    match self {
      Self::Undecided(g) | Self::Fixed(g) => g,
    }
  }

  /// Advances `Undecided` once `buf_len` passes [`super::WINDOW_MS`].
  /// Returns `(hold, switched)`: `hold` is `true` while still waiting for more audio; `switched`
  /// is `true` on the transition from `Undecided` to `Fixed`.
  fn resolve(&mut self, buf_len: usize) -> (bool, bool) {
    match *self {
      Self::Undecided(_) if buf_len <= super::WINDOW_MS as usize * 16 => (true, false),
      Self::Undecided(_) => {
        *self = Self::Fixed(WindowGeometry::new(super::GPU_LONG_WINDOW_MS, MIN_MS));
        (false, true)
      }
      Self::Fixed(_) => (false, false),
    }
  }
}

/// A rolling long-audio MOSS transcription: samples are pushed as they arrive, and overlapping
/// windows are cut at pauses and stitched as [`transcribe_long`] does, keeping a bounded buffer
/// of at most one wave of audio in memory. Created by `Model::_stream`.
pub struct Stream {
  window: StreamWindow,
  /// The whole-audio sample of `buf[0]`.
  buf_start: usize,
  /// The whole-audio sample where the next uncut base piece starts.
  base_start: usize,
  /// Ready plans already cut from `buf` while waiting for a batch wave to fill (in-memory path).
  ready: Vec<WindowPlan>,
  /// Window descriptors written to `wave_store` while waiting for a full GPU wave (spooled path).
  staged: Vec<StagedWindow>,
  wave_store: Option<Box<dyn _WaveStore>>,
  buf: SampleBuf,
  stitcher: Stitcher,
  language: Option<String>,
  hotwords: Vec<String>,
  /// Cached `batch_limit` target lanes for the resolved `window_ms`, so `push` and `flush_ready`
  /// do not re-encode the prompt suffix on every decoded audio chunk.
  target_lanes: Option<usize>,
  /// The first token of each piece, for subtitles.
  starts: Vec<usize>,
  tokens: usize,
  windows: usize,
}

impl Stream {
  pub(crate) fn with_store(
    moss: &Moss,
    window_ms: u32,
    language: Option<&str>,
    hotwords: &[String],
    auto: bool,
    capture_spans: bool,
    wave_store: Option<Box<dyn _WaveStore>>,
  ) -> Self {
    let lang = language.map(str::to_string);
    Self {
      window: StreamWindow::new(window_ms, auto),
      buf_start: 0,
      base_start: 0,
      ready: Vec::new(),
      staged: Vec::new(),
      wave_store,
      buf: SampleBuf::Empty,
      stitcher: Stitcher::with_reservoir(moss.cfg.audio.mel_bins, lang.clone(), capture_spans),
      language: lang,
      hotwords: hotwords.to_vec(),
      target_lanes: None,
      starts: Vec::new(),
      tokens: 0,
      windows: 0,
    }
  }

  /// Samples of `buf` before the base piece.
  fn lead(&self) -> usize {
    self.base_start - self.buf_start
  }

  fn window_samples(&self) -> usize {
    self.window.geom().window_samples()
  }

  fn buf_cap(&self) -> Option<usize> {
    let lanes = self.target_lanes?;
    let geom = self.window.geom();
    if self.wave_store.is_some() {
      // Spooled streams only ever hold one window + tail in RAM before staging.
      return Some(geom.window_samples().saturating_add(geom.half));
    }
    Some(stream_batch_cap(lanes, geom.base_max, geom.window_samples()))
  }

  /// Appends samples, running ready windows in batches once enough audio or lanes accumulate.
  pub fn push(&mut self, moss: &Moss, samples: &[f32]) -> Result<()> {
    let cap = self.buf_cap();
    self.buf.push_f32(samples, cap);
    self.flush_ready(moss)
  }

  /// As [`Self::push`], moving `samples` into the buffer when empty to avoid a double copy.
  pub fn push_owned(&mut self, moss: &Moss, samples: Vec<f32>) -> Result<()> {
    let cap = self.buf_cap();
    self.buf.push_owned_f32(samples, cap);
    self.flush_ready(moss)
  }

  /// Lossless PCM16 variant of [`Self::push`] for plain 16-bit WAV / raw PCM16 streams.
  pub fn push_i16(&mut self, moss: &Moss, samples: &[i16]) -> Result<()> {
    let cap = self.buf_cap();
    self.buf.push_i16(samples, cap);
    self.flush_ready(moss)
  }

  /// Lossless PCM16 variant of [`Self::push_owned`] moving `samples` when empty.
  pub fn push_owned_i16(&mut self, moss: &Moss, samples: Vec<i16>) -> Result<()> {
    let cap = self.buf_cap();
    self.buf.push_owned_i16(samples, cap);
    self.flush_ready(moss)
  }

  fn resolve_target_lanes(&mut self, moss: &Moss, window_samples: usize) -> usize {
    match self.target_lanes {
      Some(n) => n,
      None => {
        let n = match moss.gpu_batched() {
          true => moss.batch_limit(window_samples, self.language.as_deref(), &self.hotwords).max(2),
          false => 1,
        };
        self.target_lanes = Some(n);
        n
      }
    }
  }

  fn stage_plans_to_store(&mut self, plans: Vec<WindowPlan>, half: usize) -> Result<()> {
    let Some(last) = plans.last() else { return Ok(()) };
    let drain = last.samples.end - 2 * half;
    let pcm16 = self.buf.is_i16();
    let Some(store) = self.wave_store.as_mut() else { unreachable!() };
    for plan in plans {
      let win_start_ms = ((self.buf_start + plan.samples.start) / 16) as u32;
      let win_end_ms = ((self.buf_start + plan.samples.end) / 16) as u32;
      let len = plan.samples.len();
      let silent = len < HOP || self.buf.is_range_silent(&plan.samples);
      let offset = if silent { 0 } else { store.write(self.buf.range_bytes(&plan.samples))? };
      self.staged.push(StagedWindow { plan, win_start_ms, win_end_ms, offset, len, pcm16, silent });
    }
    let shrink_cap = Some(self.window.geom().window_samples().saturating_add(half));
    self.buf.drain_prefix(drain, shrink_cap);
    self.buf_start += drain;
    Ok(())
  }

  fn flush_ready(&mut self, moss: &Moss) -> Result<()> {
    let (hold, switched) = self.window.resolve(self.buf.len());
    if hold {
      return Ok(());
    }
    if switched {
      self.target_lanes = None;
    }
    let geom = self.window.geom();

    // Hold the first cut until the audio exceeds the effective outer window, matching
    // `plan_windows` (so a 57 s upload with `window_ms=60000` runs in one pass).
    if self.windows == 0
      && self.ready.is_empty()
      && self.staged.is_empty()
      && self.buf.len() <= geom.window_samples()
    {
      return Ok(());
    }

    let more = self.ready_plans();
    if let Some(last) = more.last() {
      self.base_start = last.cut_right_ms.unwrap_or_default() as usize * 16;
    }

    if self.wave_store.is_some() {
      if !more.is_empty() {
        self.stage_plans_to_store(more, geom.half)?;
      }
      if self.staged.is_empty() {
        return Ok(());
      }
      let target_lanes = self.resolve_target_lanes(moss, geom.window_samples());
      if self.staged.len() < target_lanes {
        return Ok(());
      }
      let staged = std::mem::take(&mut self.staged);
      if let Err(e) = self.run_staged(moss, &staged) {
        self.staged = staged;
        return Err(e);
      }
      if let Some(store) = self.wave_store.as_mut() {
        store.reset()?;
      }
      return Ok(());
    }

    if !more.is_empty() {
      self.ready.extend(more);
    }
    let Some(drain) = self.ready.last().map(|last| last.samples.end - 2 * geom.half) else {
      return Ok(());
    };
    let target_lanes = self.resolve_target_lanes(moss, geom.window_samples());
    // Run one full wave of `target_lanes` windows (or flush when the rolling buffer reaches its
    // one-wave cap) so long uploads stream continuously with bounded host memory.
    let window_samples = geom.window_samples();
    let batch_cap = stream_batch_cap(target_lanes, geom.base_max, window_samples);
    if !stream_ready_to_run(self.ready.len(), self.buf.len(), target_lanes, batch_cap) {
      return Ok(());
    }
    let plans = std::mem::take(&mut self.ready);
    if let Err(e) = self.run(moss, &plans) {
      self.ready = plans;
      return Err(e);
    }
    self.buf.drain_prefix(drain, None);
    self.buf_start += drain;
    Ok(())
  }

  /// The windows the buffer holds enough audio for, in buffer coordinates.
  fn ready_plans(&self) -> Vec<WindowPlan> {
    let geom = self.window.geom();
    cut_ready_buf(
      &self.buf,
      self.lead(),
      geom.base_max,
      geom.half,
      geom.window_samples(),
      self.base_start,
      self.windows == 0 && self.ready.is_empty() && self.staged.is_empty(),
    )
  }

  /// The windows left when the audio ends, planned as [`plan_windows`] would from here on.
  fn remaining_plans(&self) -> Vec<WindowPlan> {
    let geom = self.window.geom();
    cut_rest_buf(
      &self.buf,
      self.lead(),
      geom.base_max,
      geom.half,
      self.base_start,
      self.windows == 0 && self.ready.is_empty() && self.staged.is_empty(),
    )
  }

  fn run(&mut self, moss: &Moss, plans: &[WindowPlan]) -> Result<()> {
    let results = match &self.buf {
      SampleBuf::Empty => return Ok(()),
      SampleBuf::F32(buf) => {
        let slices: Vec<&[f32]> = plans.iter().map(|w| &buf[w.samples.clone()]).collect();
        moss.infer_windows(&slices, self.language.as_deref(), &self.hotwords)?
      }
      SampleBuf::I16(buf) => {
        let slices: Vec<&[i16]> = plans.iter().map(|w| &buf[w.samples.clone()]).collect();
        moss.infer_windows_i16(&slices, self.language.as_deref(), &self.hotwords)?
      }
    };
    for (plan, (raw, segs, profiles)) in plans.iter().zip(results) {
      let start = (self.buf_start + plan.samples.start) / 16;
      let end = (self.buf_start + plan.samples.end) / 16;
      let audio = match &self.buf {
        SampleBuf::Empty => None,
        SampleBuf::F32(v) => Some(PlacementAudio::F32(v, self.buf_start)),
        SampleBuf::I16(v) => Some(PlacementAudio::I16(v, self.buf_start)),
      };
      let count = self.stitcher.window_count(
        Placement::Overlap {
          win_start_ms: start as u32,
          win_end_ms: end as u32,
          cut_left_ms: plan.cut_left_ms,
          cut_right_ms: plan.cut_right_ms,
          audio,
        },
        raw,
        segs,
        profiles,
      );
      self.starts.push(self.tokens);
      self.tokens += count;
      self.windows += 1;
    }
    Ok(())
  }

  fn run_staged(&mut self, moss: &Moss, staged: &[StagedWindow]) -> Result<()> {
    let Some(store) = self.wave_store.as_deref_mut() else { unreachable!() };
    let results =
      moss.infer_windows_stored(staged, store, self.language.as_deref(), &self.hotwords)?;
    for (win, (raw, segs, profiles)) in staged.iter().zip(results) {
      let audio = (!win.silent).then_some(PlacementAudio::Stored {
        store: &mut *store,
        offset: win.offset,
        len: win.len,
        pcm16: win.pcm16,
      });
      let count = self.stitcher.window_count(
        Placement::Overlap {
          win_start_ms: win.win_start_ms,
          win_end_ms: win.win_end_ms,
          cut_left_ms: win.plan.cut_left_ms,
          cut_right_ms: win.plan.cut_right_ms,
          audio,
        },
        raw,
        segs,
        profiles,
      );
      self.stitcher.take_io_error()?;
      self.starts.push(self.tokens);
      self.tokens += count;
      self.windows += 1;
    }
    Ok(())
  }

  /// Transcribes what is left and returns the transcript and the first token of each piece.
  pub fn finish(self, moss: &Moss) -> Result<(Transcript, Vec<usize>)> {
    let (t, starts, _) = self.finish_with_reservoir(moss)?;
    Ok((t, starts))
  }

  /// Like [`Self::finish`], also returning the captured [`SpanReservoir`] when enabled.
  pub fn finish_with_reservoir(
    mut self,
    moss: &Moss,
  ) -> Result<(Transcript, Vec<usize>, Option<SpanReservoir>)> {
    let capture = self.stitcher.reservoir.is_some();
    if self.windows == 0
      && self.ready.is_empty()
      && self.staged.is_empty()
      && self.buf.len() <= self.window_samples()
    {
      return self.finish_single(moss, capture);
    }
    let rest = self.remaining_plans();
    if self.windows == 0 && self.ready.is_empty() && self.staged.is_empty() && rest.len() <= 1 {
      return self.finish_single(moss, capture);
    }
    if self.wave_store.is_some() {
      if !rest.is_empty() {
        let half = self.window.geom().half;
        self.stage_plans_to_store(rest, half)?;
      }
      let staged = std::mem::take(&mut self.staged);
      if !staged.is_empty() {
        self.run_staged(moss, &staged)?;
      }
      if let Some(store) = self.wave_store.as_mut() {
        let _ = store.reset();
      }
      let (t, res) = self.stitcher.finish_with_reservoir();
      return Ok((t, self.starts, res));
    }
    self.ready.extend(rest);
    let plans = std::mem::take(&mut self.ready);
    self.run(moss, &plans)?;
    let (t, res) = self.stitcher.finish_with_reservoir();
    Ok((t, self.starts, res))
  }

  fn finish_single(
    mut self,
    moss: &Moss,
    capture: bool,
  ) -> Result<(Transcript, Vec<usize>, Option<SpanReservoir>)> {
    let (t, res) = match &self.buf {
      SampleBuf::Empty => {
        let t = moss.transcribe(&[], self.language.as_deref(), &self.hotwords)?;
        (t, capture.then(SpanReservoir::new))
      }
      SampleBuf::F32(v) => {
        let t = moss.transcribe(v, self.language.as_deref(), &self.hotwords)?;
        let res = capture.then(|| {
          let mut r = SpanReservoir::new();
          r.capture_utterances(v, &t.utterances, &t.events);
          r
        });
        (t, res)
      }
      SampleBuf::I16(v) => {
        let f32_pcm: Vec<f32> = v.iter().map(|&s| f32::from(s) / 32768.0).collect();
        let t = moss.transcribe(&f32_pcm, self.language.as_deref(), &self.hotwords)?;
        drop(f32_pcm);
        let res = capture.then(|| {
          let mut r = SpanReservoir::new();
          r.capture_utterances_i16(v, &t.utterances, &t.events);
          r
        });
        (t, res)
      }
    };
    self.starts.push(0);
    Ok((t, self.starts, res))
  }
}

/// Transcribes pre-segmented VAD pieces while reconciling speaker IDs across pieces and mapping
/// local timestamps back into the original audio (left-biased for end times at seams).
pub(super) fn transcribe_pieces(
  moss: &Moss,
  pcm: &[f32],
  pieces: &[Vec<Range<usize>>],
  language: Option<&str>,
  hotwords: &[String],
  mut on_piece: impl FnMut(Piece<'_>) -> ControlFlow<()>,
) -> Result<Transcript> {
  // Avoid packing disjoint VAD ranges across large silence gaps (> 5 s) so segments cannot
  // stretch across long removed pauses.
  let max_gap_samples = MAX_VAD_GAP_MS * 16;
  let mut split_pieces: Vec<Vec<Range<usize>>> = Vec::new();
  for group in pieces {
    let mut cur: Vec<Range<usize>> = Vec::new();
    for r in group {
      if let Some(prev) = cur.last()
        && r.start.saturating_sub(prev.end) > max_gap_samples
      {
        split_pieces.push(std::mem::take(&mut cur));
      }
      cur.push(r.clone());
    }
    if !cur.is_empty() {
      split_pieces.push(cur);
    }
  }
  let count = split_pieces.len();
  let lang_owned = language.map(str::to_string);
  let mels = moss.cfg.audio.mel_bins;
  let mut stitch = Stitcher::new(mels, lang_owned);

  let mut index = 0;
  while index < count {
    let end = (index + super::MAX_LANES).min(count);
    let audios: Vec<std::borrow::Cow<'_, [f32]>> = split_pieces[index..end]
      .iter()
      .map(|ranges| match &ranges[..] {
        [r] => std::borrow::Cow::Borrowed(&pcm[r.clone()]),
        _ => {
          std::borrow::Cow::Owned(ranges.iter().flat_map(|r| &pcm[r.clone()]).copied().collect())
        }
      })
      .collect();
    let slices: Vec<&[f32]> = audios.iter().map(|a| a.as_ref()).collect();
    let results = moss.infer_windows(&slices, language, hotwords)?;
    for (offset, (raw, raw_segs, profiles)) in results.into_iter().enumerate() {
      let index = index + offset;
      let ranges = &split_pieces[index];
      let start_ms = ranges.first().map_or(0, |r| (r.start / 16) as u32);
      let piece_transcript = stitch.window(Placement::Pieces { ranges }, raw, raw_segs, profiles);
      if on_piece(Piece { index, count, start_ms, transcript: &piece_transcript }).is_break() {
        return Err(Error::Cancelled);
      }
    }
    index = end;
  }
  Ok(stitch.finish())
}

#[cfg(test)]
#[path = "long_tests.rs"]
mod tests;
