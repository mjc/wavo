// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Overlapping windowed inference and cross-window speaker stitching for MOSS-Transcribe-Diarize.

use std::collections::{HashMap, HashSet};
use std::ops::{ControlFlow, Range};

use super::Moss;
use super::parse::{GlobalSpeaker, LocalSpeaker, Segment, to_transcript};
use crate::error::{Error, Result};
use crate::redimnet::SpanReservoir;
use crate::speakers::{apply_speaker_map, apply_speaker_map_slice};
use crate::split::{MIN_MS, MIN_TAIL};
use crate::whisper::frontend::HOP;
use crate::{Piece, Transcript, Utterance};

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
fn cut_ready(
  buf: &[f32],
  lead: usize,
  base_max: usize,
  half: usize,
  window_samples: usize,
  base_start: usize,
  first: bool,
) -> Vec<WindowPlan> {
  if first && buf.len() <= window_samples {
    return Vec::new();
  }
  let mut plans = Vec::new();
  let (mut lead, mut base, mut first) = (lead, base_start, first);
  // Enough for the cut to be unclamped and for its right overlap to be in the buffer.
  let need = base_max + MIN_TAIL.max(half);
  while buf.len() - lead >= need {
    let cut = crate::split::cut_one(&buf[lead..], (base_max / 16) as u32)
      .expect("the buffer is past the base window");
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

/// The windows left when `buf` ends, planned from `lead`/`base_start` as [`plan_windows`] would
/// from here on.
fn cut_rest(
  buf: &[f32],
  lead: usize,
  base_max: usize,
  half: usize,
  base_start: usize,
  first: bool,
) -> Vec<WindowPlan> {
  let ranges = crate::split(&buf[lead..], (base_max / 16) as u32);
  let last = ranges.len() - 1;
  ranges
    .iter()
    .enumerate()
    .map(|(i, r)| WindowPlan {
      samples: (lead + r.start).saturating_sub(half)..match i == last {
        true => buf.len(),
        false => (lead + r.end + half).min(buf.len()),
      },
      cut_left_ms: (!(first && i == 0)).then_some(((base_start + r.start) / 16) as u32),
      cut_right_ms: (i < last).then_some(((base_start + r.end) / 16) as u32),
    })
    .collect()
}

/// Sub-waves of ready windows a rolling stream queues before blocking on inference, so
/// `on_gpu_group` refills lanes as they finish instead of draining 8->1 at every wave's tail.
/// It matches `transcribe_long`'s wave of 8 sub-waves, so a full episode runs in one wave.
const REFILL_WAVES: usize = 8;

/// Cap on the queued refill samples in bytes, so wide lanes or long windows cut [`REFILL_WAVES`]
/// back instead of holding `lanes * waves * base` audio without bound. At 256 MiB and a 60 s
/// window (`base_max` 800k samples) 8 lanes queue 8 waves (about 209 MB) and 16 lanes 5 waves
/// (about 260 MB); at 120 s (`base_max` 1.76M) 8 lanes queue 4 waves (about 233 MB) and 16 lanes
/// 2 waves (about 233 MB). It bounds the host sample buffer only, not the model or its KV cache.
const REFILL_BYTES: usize = 256 << 20;

/// The refill sub-waves queued for `target_lanes` lanes: [`REFILL_WAVES`], fewer when that many
/// would hold more than [`REFILL_BYTES`], and never none.
fn refill_waves(target_lanes: usize, base_max: usize) -> usize {
  let wave_bytes = target_lanes.saturating_mul(base_max).saturating_mul(std::mem::size_of::<f32>());
  if wave_bytes == 0 {
    return REFILL_WAVES;
  }
  (REFILL_BYTES / wave_bytes).clamp(1, REFILL_WAVES)
}

/// The rolling buffer's cap in samples for `target_lanes` lanes: [`refill_waves`] waves of base
/// pieces plus one window of overlap, never under two default windows.
fn stream_batch_cap(target_lanes: usize, base_max: usize, window_samples: usize) -> usize {
  let waves = target_lanes
    .saturating_mul(refill_waves(target_lanes, base_max))
    .saturating_mul(base_max)
    .saturating_add(window_samples);
  (2 * super::WINDOW_MS as usize * 16).max(window_samples).max(waves)
}

/// Whether a rolling stream blocks on a wave now: enough queued windows to keep lanes fed across
/// sub-waves, or the buffer at its cap (so memory stays bounded when lanes are slower).
fn stream_ready_to_run(
  ready: usize,
  buf_len: usize,
  refill_lanes: usize,
  batch_cap: usize,
) -> bool {
  ready >= refill_lanes || buf_len >= batch_cap
}

/// Reserves the full buffer cap once the buffer is near one wave, so a long upload allocates and
/// copies once instead of doubling (29 MiB -> 58 MiB) right before draining; short clips never
/// reach one wave and keep their small buffer.
fn reserve_stream_buf(buf: &mut Vec<f32>, one_wave: usize, batch_cap: usize) {
  if buf.len() >= one_wave && buf.capacity() < batch_cap {
    buf.reserve_exact(batch_cap - buf.len());
  }
}

/// Hands `samples` to `buf` without copying when `buf` is empty and `samples` is at least as large
/// as the capacity `buf` keeps: the producer's buffer moves in. A pre-sized multi-wave buffer
/// survives, because a smaller `samples` is copied into it instead of replacing it.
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
enum Placement<'a> {
  /// Consecutive overlapping window spanning `win_start_ms..win_end_ms`, deduplicated around
  /// optional ownership cuts.
  Overlap {
    win_start_ms: u32,
    win_end_ms: u32,
    cut_left_ms: Option<u32>,
    cut_right_ms: Option<u32>,
    audio: Option<(&'a [f32], usize)>,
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
          if let (Some(reservoir), Some((buf, buf_start))) = (self.reservoir.as_mut(), audio) {
            capture_clean_window_spans(reservoir, &global_segs, &self.prev_emitted, buf, buf_start);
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
/// of a few waves of audio in memory. Created by `Model::_stream`.
pub struct Stream {
  window: StreamWindow,
  /// The whole-audio sample of `buf[0]`.
  buf_start: usize,
  /// The whole-audio sample where the next uncut base piece starts.
  base_start: usize,
  /// Ready plans already cut from `buf` while waiting for a batch wave to fill.
  ready: Vec<WindowPlan>,
  buf: Vec<f32>,
  stitcher: Stitcher,
  language: Option<String>,
  hotwords: Vec<String>,
  /// Cached `batch_limit` target lanes for the resolved `window_ms`, so `flush_ready` does not
  /// re-encode the prompt suffix on every decoded audio chunk.
  target_lanes: Option<usize>,
  /// The first token of each piece, for subtitles.
  starts: Vec<usize>,
  tokens: usize,
  windows: usize,
}

impl Stream {
  pub(crate) fn with_reservoir(
    moss: &Moss,
    window_ms: u32,
    language: Option<&str>,
    hotwords: &[String],
    auto: bool,
    capture_spans: bool,
  ) -> Self {
    let lang = language.map(str::to_string);
    // Start empty so the first owned handoff moves its buffer in; `reserve_stream_buf` sizes a
    // multi-wave buffer once the stream reaches one wave.
    let buf = Vec::new();
    Self {
      window: StreamWindow::new(window_ms, auto),
      buf_start: 0,
      base_start: 0,
      ready: Vec::new(),
      buf,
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

  /// Appends samples, running ready windows in batches once enough audio or lanes accumulate.
  pub fn push(&mut self, moss: &Moss, samples: &[f32]) -> Result<()> {
    self.buf.extend_from_slice(samples);
    self.flush_ready(moss)
  }

  /// As [`Self::push`], moving `samples` into the buffer when empty to avoid a double copy.
  pub fn push_owned(&mut self, moss: &Moss, samples: Vec<f32>) -> Result<()> {
    handoff_samples(&mut self.buf, samples);
    self.flush_ready(moss)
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
    if self.windows == 0 && self.ready.is_empty() && self.buf.len() <= geom.window_samples() {
      return Ok(());
    }

    let more = self.ready_plans();
    if let Some(last) = more.last() {
      self.base_start = last.cut_right_ms.unwrap_or_default() as usize * 16;
      self.ready.extend(more);
    }
    let Some(last) = self.ready.last() else { return Ok(()) };
    // Accumulate enough ready windows to fill `target_lanes` (capped at `batch_cap`) so MOSS runs
    // full multi-lane GPU waves instead of flushing early and draining half-empty lanes.
    let target_lanes = match self.target_lanes {
      Some(n) => n,
      None => {
        let n = match moss.gpu_batched() {
          true => {
            moss.batch_limit(geom.window_samples(), self.language.as_deref(), &self.hotwords).max(2)
          }
          false => 1,
        };
        self.target_lanes = Some(n);
        n
      }
    };
    // Queue several waves so the GPU's lane refill has windows to pull as lanes finish, and
    // reserve their buffer up front: near one wave the Vec would otherwise double right before
    // the wave drains it.
    let window_samples = geom.window_samples();
    let batch_cap = stream_batch_cap(target_lanes, geom.base_max, window_samples);
    let one_wave = target_lanes.saturating_mul(geom.base_max).saturating_add(window_samples);
    reserve_stream_buf(&mut self.buf, one_wave, batch_cap);
    let refill_lanes = target_lanes.saturating_mul(refill_waves(target_lanes, geom.base_max));
    if !stream_ready_to_run(self.ready.len(), self.buf.len(), refill_lanes, batch_cap) {
      return Ok(());
    }
    let drain = last.samples.end - 2 * geom.half;
    let plans = std::mem::take(&mut self.ready);
    if let Err(e) = self.run(moss, &plans) {
      self.ready = plans;
      return Err(e);
    }
    self.buf.drain(..drain);
    self.buf_start += drain;
    Ok(())
  }

  /// The windows the buffer holds enough audio for, in buffer coordinates.
  fn ready_plans(&self) -> Vec<WindowPlan> {
    let geom = self.window.geom();
    cut_ready(
      &self.buf,
      self.lead(),
      geom.base_max,
      geom.half,
      geom.window_samples(),
      self.base_start,
      self.windows == 0 && self.ready.is_empty(),
    )
  }

  /// The windows left when the audio ends, planned as [`plan_windows`] would from here on.
  fn remaining_plans(&self) -> Vec<WindowPlan> {
    let geom = self.window.geom();
    cut_rest(
      &self.buf,
      self.lead(),
      geom.base_max,
      geom.half,
      self.base_start,
      self.windows == 0 && self.ready.is_empty(),
    )
  }

  fn run(&mut self, moss: &Moss, plans: &[WindowPlan]) -> Result<()> {
    let slices: Vec<&[f32]> = plans.iter().map(|w| &self.buf[w.samples.clone()]).collect();
    let results = moss.infer_windows(&slices, self.language.as_deref(), &self.hotwords)?;
    drop(slices);
    for (plan, (raw, segs, profiles)) in plans.iter().zip(results) {
      let start = (self.buf_start + plan.samples.start) / 16;
      let end = (self.buf_start + plan.samples.end) / 16;
      let count = self.stitcher.window_count(
        Placement::Overlap {
          win_start_ms: start as u32,
          win_end_ms: end as u32,
          cut_left_ms: plan.cut_left_ms,
          cut_right_ms: plan.cut_right_ms,
          audio: Some((&self.buf, self.buf_start)),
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
    if self.windows == 0 && self.ready.is_empty() && self.buf.len() <= self.window_samples() {
      let t = moss.transcribe(&self.buf, self.language.as_deref(), &self.hotwords)?;
      self.starts.push(0);
      let res = capture.then(|| {
        let mut r = SpanReservoir::new();
        r.capture_utterances(&self.buf, &t.utterances, &t.events);
        r
      });
      return Ok((t, self.starts, res));
    }
    let rest = self.remaining_plans();
    if self.windows == 0 && self.ready.is_empty() && rest.len() <= 1 {
      let t = moss.transcribe(&self.buf, self.language.as_deref(), &self.hotwords)?;
      self.starts.push(0);
      let res = capture.then(|| {
        let mut r = SpanReservoir::new();
        r.capture_utterances(&self.buf, &t.utterances, &t.events);
        r
      });
      return Ok((t, self.starts, res));
    }
    self.ready.extend(rest);
    let plans = std::mem::take(&mut self.ready);
    self.run(moss, &plans)?;
    let (t, res) = self.stitcher.finish_with_reservoir();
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
mod tests {
  use super::*;

  #[test]
  fn capture_clean_window_spans_skips_cross_speaker_and_out_of_buf_overlaps() {
    let seg = |spk, start_ms, end_ms| Segment {
      speaker: GlobalSpeaker(spk),
      start_ms,
      end_ms,
      text: String::new(),
      events: Vec::new(),
    };
    let buf: Vec<f32> = (0..(10_000 * 16)).map(|i| i as f32).collect();
    let global = vec![seg(1, 0, 2000), seg(2, 1500, 3000), seg(1, 4000, 6000), seg(2, 6000, 8000)];
    let kept = vec![seg(1, 0, 2000), seg(1, 4000, 6000), seg(2, 6000, 8000)];
    let mut r = SpanReservoir::new();
    capture_clean_window_spans(&mut r, &global, &kept, &buf, 0);
    let clips = r.build_clips(2);
    assert_eq!(clips[0].clean_ms, 2000);
    assert_eq!(clips[0].spans, vec![(4000, 6000)]);
    assert_eq!(clips[1].clean_ms, 2000);
    assert_eq!(clips[1].spans, vec![(6000, 8000)]);
  }

  fn seg(start_ms: u32, end_ms: u32, speaker: u32, text: &str) -> Segment<LocalSpeaker> {
    Segment {
      start_ms,
      end_ms,
      speaker: LocalSpeaker(speaker),
      text: text.to_string(),
      events: Vec::new(),
    }
  }

  fn gseg(start_ms: u32, end_ms: u32, speaker: u32, text: &str) -> Segment<GlobalSpeaker> {
    Segment {
      start_ms,
      end_ms,
      speaker: GlobalSpeaker(speaker),
      text: text.to_string(),
      events: Vec::new(),
    }
  }

  fn constant_profile(vals: &[f32], frames: usize) -> MelProfile {
    let mut p = MelProfile::new(vals.len());
    for _ in 0..frames {
      p.add_frame(vals);
    }
    p
  }

  #[test]
  fn window_planning_overlaps_around_quiet_cuts() {
    let pcm = vec![0.0f32; 16_000 * 100]; // 100 s
    let plans = plan_windows(&pcm, 45_000);
    assert!(plans.len() >= 3);
    assert_eq!(plans[0].samples.start, 0);
    assert_eq!(plans[0].cut_left_ms, None);
    assert!(plans[0].cut_right_ms.is_some());
    assert_eq!(plans.last().unwrap().samples.end, pcm.len());
    assert_eq!(plans.last().unwrap().cut_right_ms, None);
    for pair in plans.windows(2) {
      let cut_samples = pair[0].cut_right_ms.unwrap() as usize * 16;
      assert_eq!(pair[0].cut_right_ms, pair[1].cut_left_ms);
      assert!(pair[0].samples.end > cut_samples);
      assert!(pair[1].samples.start < cut_samples);
    }

    // Short audio fits in one window with no overlap cuts.
    let short = vec![0.0f32; 16_000 * 20];
    let one = plan_windows(&short, 45_000);
    assert_eq!(
      one,
      [WindowPlan { samples: 0..short.len(), cut_left_ms: None, cut_right_ms: None }]
    );
  }

  #[test]
  fn streaming_windows_match_plan_windows() {
    let pauses = [(8_000, 600), (21_000, 500), (45_000, 400), (77_000, 700)];
    for ms in [12_000, 47_400, 100_000, 130_000, 300_000] {
      let pcm = audio(ms, &pauses);
      for window in [5_000, 15_000, 25_000, 45_000, 60_000, 120_000] {
        let expected = plan_windows(&pcm, window);
        for chunk in [4_096, 16_000, 100_000] {
          let got = streamed(&pcm, window, chunk, false);
          assert_eq!(got, expected, "{ms} ms, {window} ms window, {chunk} chunks");
        }
      }
    }

    // On a batched GPU with no window asked for, the model's window is held until the audio
    // passes it, then the long-audio window is used.
    for ms in [100_000, 130_000, 300_000] {
      let pcm = audio(ms, &pauses);
      let window = match pcm.len() > super::super::WINDOW_MS as usize * 16 {
        true => super::super::GPU_LONG_WINDOW_MS,
        false => super::super::WINDOW_MS,
      };
      let got = streamed(&pcm, super::super::WINDOW_MS, 16_000, true);
      assert_eq!(got, plan_windows(&pcm, window), "{ms} ms");
    }

    // Audio that fits inside an explicit outer window must stay in one pass (no split at 55 s).
    let fit_57s = audio(57_000, &pauses);
    assert_eq!(
      streamed(&fit_57s, 60_000, 16_000, false),
      plan_windows(&fit_57s, 60_000),
      "57 s upload with window_ms=60000"
    );
  }

  #[test]
  fn stream_queues_refill_waves_and_presizes_its_buffer() {
    let (base, window, lanes) = (800_000usize, 960_000usize, 8usize);
    let cap = stream_batch_cap(lanes, base, window);
    let one = lanes * base + window;
    assert!(cap > one, "refill queues more than one wave");
    assert!(cap <= refill_waves(lanes, base) * one, "and no more than the waves it waits for");
    // Short windows keep the old 2x default-window floor.
    assert_eq!(stream_batch_cap(2, 1_000, window), 2 * super::super::WINDOW_MS as usize * 16);

    // A wave runs only once the refill queue is full or the buffer hits its cap.
    let refill = lanes * refill_waves(lanes, base);
    assert!(!stream_ready_to_run(lanes, one, refill, cap));
    assert!(stream_ready_to_run(refill, 0, refill, cap));
    assert!(stream_ready_to_run(0, cap, refill, cap));

    // A short clip keeps its buffer; near one wave the multi-wave cap is reserved once.
    let mut short = Vec::with_capacity(4_096);
    short.extend(std::iter::repeat_n(0.0, window));
    let small = short.capacity();
    reserve_stream_buf(&mut short, one, cap);
    assert_eq!(short.capacity(), small);

    let mut long = Vec::new();
    long.extend(std::iter::repeat_n(0.0, one));
    reserve_stream_buf(&mut long, one, cap);
    let reserved = long.capacity();
    assert_eq!(reserved, cap, "reserves batch_cap without double-adding window_samples");
    reserve_stream_buf(&mut long, one, cap);
    assert_eq!(long.capacity(), reserved, "the reserve is a no-op once sized");
  }

  #[test]
  fn refill_waves_stay_within_the_byte_cap() {
    let window = 960_000usize;
    for base in [800_000usize, 1_760_000] {
      for lanes in [8usize, 16] {
        let waves = refill_waves(lanes, base);
        let queued = lanes * waves * base * 4;
        assert!((1..=REFILL_WAVES).contains(&waves));
        assert!(queued <= REFILL_BYTES, "{lanes} lanes, {base} base: {queued} bytes");
        assert!(
          waves == REFILL_WAVES || lanes * (waves + 1) * base * 4 > REFILL_BYTES,
          "another wave would not fit"
        );
        let cap = stream_batch_cap(lanes, base, window);
        assert!(cap <= REFILL_BYTES / 4 + window, "the rolling buffer stays capped");
      }
    }

    // The wave that removes the 8->1 drains still fits 8 lanes of a 60 s window; 16 lanes queue
    // fewer waves to stay in the same budget, but more than the old two.
    assert_eq!(refill_waves(8, 800_000), REFILL_WAVES);
    assert!(refill_waves(16, 800_000) < refill_waves(8, 800_000));
    assert!(refill_waves(16, 800_000) > 2);
    // A huge base still queues one wave, so a wave always runs.
    assert_eq!(refill_waves(16, 1 << 30), 1);
  }

  #[test]
  fn push_owned_handoff_moves_the_producers_buffer() {
    // The first handoff moves the producer's buffer in, with no copy.
    let samples = vec![0.25f32; 1 << 20];
    let ptr = samples.as_ptr();
    let mut buf = Vec::new();
    handoff_samples(&mut buf, samples);
    assert_eq!(buf.as_ptr(), ptr, "the producer's buffer moved in");

    // A pre-sized multi-wave buffer survives a smaller handoff.
    let mut buf = Vec::with_capacity(1 << 22);
    let reserved = buf.as_ptr();
    handoff_samples(&mut buf, vec![0.5f32; 16]);
    assert_eq!(buf.as_ptr(), reserved, "the reserved buffer is kept");
    assert_eq!(buf.len(), 16);

    // An at-least-as-large producer buffer still moves into an empty reserved one.
    let mut buf = Vec::with_capacity(1 << 22);
    let larger = vec![0.5f32; 1 << 22];
    let ptr = larger.as_ptr();
    handoff_samples(&mut buf, larger);
    assert_eq!(buf.as_ptr(), ptr, "a larger buffer replaces the reserved one");
  }

  /// A tone whose level swings like syllables, with `pauses` filled by a low noise floor.
  fn audio(ms: usize, pauses: &[(usize, usize)]) -> Vec<f32> {
    use std::f32::consts::TAU;
    let mut x = 1u32;
    (0..ms * 16)
      .map(|i| {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        let noise = 0.001 * ((x >> 8) as f32 / (1 << 23) as f32 - 1.0);
        let t = i / 16;
        if pauses.iter().any(|&(s, n)| (s..s + n).contains(&t)) {
          noise
        } else {
          let level = 0.3 + 0.2 * (TAU * 4.0 * i as f32 / 16000.0).sin();
          level * (TAU * 180.0 * i as f32 / 16000.0).sin() + noise
        }
      })
      .collect()
  }

  /// The windows the rolling planner makes for `pcm`, pushed in `chunk`-sample pieces, as the
  /// whole audio's ranges: the same as `Stream::push` and `Stream::finish`, without inference.
  fn streamed(pcm: &[f32], window: u32, chunk: usize, auto: bool) -> Vec<WindowPlan> {
    let effective = |w: u32| {
      let overlap = OVERLAP_MS.min(w / 4);
      let half = ((overlap as usize / 2) * 16 / HOP) * HOP;
      (half, (w.saturating_sub(overlap).max(MIN_MS) as usize) * 16)
    };
    let mut window = window;
    let mut auto = auto;
    let (mut half, mut base_max) = effective(window);
    let mut buf: Vec<f32> = Vec::new();
    let (mut buf_start, mut base_start, mut windows) = (0, 0, 0);
    let mut out = Vec::new();
    let whole = |p: WindowPlan, buf_start: usize| WindowPlan {
      samples: buf_start + p.samples.start..buf_start + p.samples.end,
      cut_left_ms: p.cut_left_ms,
      cut_right_ms: p.cut_right_ms,
    };
    for c in pcm.chunks(chunk) {
      buf.extend_from_slice(c);
      if auto && buf.len() > super::super::WINDOW_MS as usize * 16 {
        window = super::super::GPU_LONG_WINDOW_MS;
        (half, base_max) = effective(window);
        auto = false;
      }
      if auto {
        continue;
      }
      loop {
        let lead = base_start - buf_start;
        let plans =
          cut_ready(&buf, lead, base_max, half, window as usize * 16, base_start, windows == 0);
        let Some(last) = plans.last() else { break };
        let drain = last.samples.end - 2 * half;
        let base = last.cut_right_ms.unwrap() as usize * 16;
        windows += plans.len();
        out.extend(plans.into_iter().map(|p| whole(p, buf_start)));
        buf.drain(..drain);
        buf_start += drain;
        base_start = base;
      }
    }
    let lead = base_start - buf_start;
    if windows == 0 && buf.len() <= window as usize * 16 {
      // `Stream::finish` transcribes short audio in one pass, without planning.
      out.push(WindowPlan { samples: 0..buf.len(), cut_left_ms: None, cut_right_ms: None });
      return out;
    }
    let rest = cut_rest(&buf, lead, base_max, half, base_start, windows == 0);
    out.extend(rest.into_iter().map(|p| whole(p, buf_start)));
    out
  }

  #[test]
  fn overlap_reconciles_permuted_speakers_and_dedups_boundary() {
    let mut tracker = SpeakerTracker::new(4);
    let empty_prof = HashMap::new();
    let empty_bg = MelProfile::new(4);

    // Window 0: S01 -> global 1, S02 -> global 2.
    let w0_local = [
      seg(1_000, 5_000, 1, "Welcome to the show."),
      seg(42_000, 44_500, 1, "Let us hand it over."),
      seg(44_800, 48_000, 2, "Thanks for having me."),
    ];
    let map0 = tracker.reconcile(&[], &w0_local, &empty_prof, &empty_bg, None);
    assert_eq!(map0[&LocalSpeaker(1)], GlobalSpeaker(1));
    assert_eq!(map0[&LocalSpeaker(2)], GlobalSpeaker(2));
    let w0_global: Vec<Segment<GlobalSpeaker>> = w0_local
      .iter()
      .cloned()
      .map(|s| {
        let g = map0[&s.speaker];
        s.map_speaker(|_| g)
      })
      .collect();
    let (kept0, def0) = select_kept_segments(&w0_global, &[], &[], None, Some(45_000));
    assert_eq!(kept0.len(), 2); // 44.8-48.0 midpoint is 46.4 >= 45.0 -> owned by window 1.

    // Window 1 swaps speaker numbering: local S01 is global 2, local S02 is global 1, plus new S03.
    let w1_local = [
      seg(42_100, 44_600, 2, "Let us hand it over."),
      seg(44_700, 48_100, 1, "Thanks for having me."),
      seg(50_000, 54_000, 3, "I am speaker three."),
    ];
    let map1 =
      tracker.reconcile(&w0_global, &w1_local, &empty_prof, &empty_bg, Some((40_000, 50_000)));
    assert_eq!(map1[&LocalSpeaker(2)], GlobalSpeaker(1));
    assert_eq!(map1[&LocalSpeaker(1)], GlobalSpeaker(2));
    assert_eq!(map1[&LocalSpeaker(3)], GlobalSpeaker(3));

    let w1_global: Vec<Segment<GlobalSpeaker>> = w1_local
      .iter()
      .cloned()
      .map(|s| {
        let g = map1[&s.speaker];
        s.map_speaker(|_| g)
      })
      .collect();
    let (kept1, _) = select_kept_segments(&w1_global, &kept0, &def0, Some(45_000), None);
    assert_eq!(kept1.len(), 2);
    assert_eq!(kept1[0].speaker, GlobalSpeaker(2));
    assert_eq!(kept1[0].text, "Thanks for having me.");
    assert_eq!(kept1[1].speaker, GlobalSpeaker(3));
    assert_eq!(kept1[1].text, "I am speaker three.");
  }

  #[test]
  fn mel_centroid_fallback_relinks_returning_speaker_after_gap() {
    let mut tracker = SpeakerTracker::new(4);
    let voice_a = [0.9f32, -0.5, 0.4, -0.2];
    let voice_b = [-0.6f32, 0.8, -0.3, 0.5];
    let bg_frame = [0.15f32, 0.15, 0.05, 0.15];

    let mut prof0 = HashMap::new();
    prof0.insert(LocalSpeaker(1), constant_profile(&voice_a, 80));
    prof0.insert(LocalSpeaker(2), constant_profile(&voice_b, 80));
    let bg0 = constant_profile(&bg_frame, 160);
    let w0_local = [seg(0, 4_000, 1, "Host opening"), seg(5_000, 9_000, 2, "Guest reply")];
    let w0_global = [gseg(0, 4_000, 1, "Host opening"), gseg(5_000, 9_000, 2, "Guest reply")];
    let map0 = tracker.reconcile(&[], &w0_local, &prof0, &bg0, None);
    assert_eq!(map0[&LocalSpeaker(1)], GlobalSpeaker(1));
    assert_eq!(map0[&LocalSpeaker(2)], GlobalSpeaker(2));

    // Window 1 has no overlap speech, and voice_a returns as local S01 with slight perturbation.
    let voice_a_return = [0.88f32, -0.48, 0.42, -0.19];
    let mut prof1 = HashMap::new();
    prof1.insert(LocalSpeaker(1), constant_profile(&voice_a_return, 70));
    let bg1 = constant_profile(&bg_frame, 70);
    let w1 = [seg(60_000, 64_000, 1, "Host returning")];
    let map1 = tracker.reconcile(&w0_global, &w1, &prof1, &bg1, Some((50_000, 60_000)));
    assert_eq!(map1[&LocalSpeaker(1)], GlobalSpeaker(1));
  }

  #[test]
  fn boundary_jitter_duplicate_is_dropped() {
    let prev = [gseg(43_800, 45_600, 1, "This line landed near the cut.")];
    // Window 1 jitters the same line slightly later so its midpoint crosses 45_000.
    let cur = [
      gseg(44_200, 46_000, 1, "This line landed near the cut."),
      gseg(47_000, 49_500, 2, "Completely different next line."),
    ];
    let (kept, _) = select_kept_segments(&cur, &prev, &[], Some(45_000), None);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].text, "Completely different next line.");
  }

  #[test]
  fn opposite_jitter_preserves_one_copy_and_distinct_yes_kept() {
    // Window 0 mid = 45_100 >= 45_000 (deferred), window 1 mid = 44_900 < 45_000 (would drop).
    let w0 = [gseg(43_800, 46_400, 1, "Straddling utterance.")];
    let (kept0, def0) = select_kept_segments(&w0, &[], &[], None, Some(45_000));
    assert!(kept0.is_empty());
    assert_eq!(def0.len(), 1);

    let w1 = [gseg(43_600, 46_200, 1, "Straddling utterance.")];
    let (kept1, _) = select_kept_segments(&w1, &kept0, &def0, Some(45_000), None);
    assert_eq!(kept1.len(), 1);
    assert_eq!(kept1[0].text, "Straddling utterance.");

    // Distinct adjacent "Yes" from a different speaker with disjoint interval must be kept.
    let prev = [gseg(44_500, 44_900, 1, "Yes")];
    let cur = [gseg(45_100, 45_400, 2, "Yes")];
    let (kept, _) = select_kept_segments(&cur, &prev, &[], Some(45_000), None);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].speaker, GlobalSpeaker(2));

    // A segment starting exactly at `cut_right_ms` must be deferred so backward jitter or a miss
    // in the next window rescues it instead of dropping it from both windows.
    let at_cut = [gseg(45_000, 46_200, 1, "Starts on the cut.")];
    let (kept_c0, def_c0) = select_kept_segments(&at_cut, &[], &[], None, Some(45_000));
    assert!(kept_c0.is_empty());
    assert_eq!(def_c0.len(), 1);
    let jitter_back = [gseg(43_600, 44_800, 1, "Starts on the cut.")];
    let (kept_c1, _) = select_kept_segments(&jitter_back, &kept_c0, &def_c0, Some(45_000), None);
    assert_eq!(kept_c1.len(), 1);
    assert_eq!(kept_c1[0].text, "Starts on the cut.");

    assert_eq!(dedup_plain_overlap("hello world again", "world again next"), "next");
    // Asymmetric shorter/longer sentences must not be treated as duplicates.
    assert!(text_similarity("Yes", "Yes we should leave") < DEDUP_TEXT_SIM);
  }

  #[test]
  fn single_speaker_background_degeneracy_relinks_same_voice_only() {
    let mut tracker = SpeakerTracker::new(4);
    let voice_a = [0.9f32, -0.5, 0.4, -0.2];
    let voice_b = [-0.6f32, 0.8, -0.3, 0.5];

    // Window 0 has a single speaker, so `global_speech` equals speaker 1's centroid.
    let mut prof0 = HashMap::new();
    prof0.insert(LocalSpeaker(1), constant_profile(&voice_a, 80));
    let bg0 = constant_profile(&voice_a, 80);
    let w0 = [seg(0, 4_000, 1, "Solo speaker")];
    tracker.reconcile(&[], &w0, &prof0, &bg0, None);

    // Same voice returning after a gap must still map to S1.
    let mut prof1 = HashMap::new();
    prof1.insert(LocalSpeaker(1), constant_profile(&[0.88f32, -0.48, 0.42, -0.19], 70));
    let bg1 = constant_profile(&[0.88f32, -0.48, 0.42, -0.19], 70);
    let map_same = tracker.reconcile(&[], &[seg(60_000, 64_000, 1, "Again")], &prof1, &bg1, None);
    assert_eq!(map_same[&LocalSpeaker(1)], GlobalSpeaker(1));

    // A genuinely different voice must still get a fresh ID (S2).
    let mut tracker2 = SpeakerTracker::new(4);
    tracker2.reconcile(&[], &w0, &prof0, &bg0, None);
    let mut prof_other = HashMap::new();
    prof_other.insert(LocalSpeaker(1), constant_profile(&voice_b, 70));
    let bg_other = constant_profile(&voice_b, 70);
    let map_other =
      tracker2.reconcile(&[], &[seg(60_000, 64_000, 1, "Other")], &prof_other, &bg_other, None);
    assert_eq!(map_other[&LocalSpeaker(1)], GlobalSpeaker(2));
  }

  #[test]
  fn duplicate_centroids_do_not_deadlock_margin_check() {
    let mut tracker = SpeakerTracker::new(4);
    let voice_a = [0.9f32, -0.5, 0.4, -0.2];
    let voice_b = [-0.6f32, 0.8, -0.3, 0.5];
    let bg_frame = [0.15f32, 0.15, 0.05, 0.15];

    // Window 0 establishes global S1 (voice_a) and S2 (voice_b).
    let mut prof0 = HashMap::new();
    prof0.insert(LocalSpeaker(1), constant_profile(&voice_a, 80));
    prof0.insert(LocalSpeaker(2), constant_profile(&voice_b, 80));
    let bg0 = constant_profile(&bg_frame, 160);
    let w0_local = [seg(0, 4_000, 1, "Speaker A"), seg(5_000, 9_000, 2, "Speaker B")];
    let w0_global = [gseg(0, 4_000, 1, "Speaker A"), gseg(5_000, 9_000, 2, "Speaker B")];
    tracker.reconcile(&[], &w0_local, &prof0, &bg0, None);

    // Simulate a prior false split that left a near-duplicate centroid S3 for voice_b.
    tracker.profiles.push(constant_profile(&[-0.58f32, 0.82, -0.28, 0.48], 80));
    assert_eq!(tracker.profiles.len(), 3);

    // Window 1 sees voice_b return after a gap: should consolidate onto canonical S2, not spawn S4.
    let mut prof1 = HashMap::new();
    prof1.insert(LocalSpeaker(1), constant_profile(&[-0.59f32, 0.81, -0.29, 0.49], 70));
    let bg1 = constant_profile(&bg_frame, 70);
    let w1 = [seg(60_000, 64_000, 1, "Speaker B returns")];
    let map1 = tracker.reconcile(&w0_global, &w1, &prof1, &bg1, Some((50_000, 60_000)));
    assert_eq!(map1[&LocalSpeaker(1)], GlobalSpeaker(2));
    assert_eq!(tracker.profiles.len(), 3);
  }

  #[test]
  fn episode_merge_collapses_duplicate_mel_profiles_without_merging_distinct() {
    let mut tracker = SpeakerTracker::new(4);
    let voice_a = [0.9f32, -0.5, 0.4, -0.2];
    let voice_a_dup = [0.87f32, -0.47, 0.39, -0.21];
    let voice_b = [-0.6f32, 0.8, -0.3, 0.5];
    let short_a = [0.9f32, -0.5, 0.4, -0.2];
    let bg_frame = [0.15f32, 0.15, 0.05, 0.15];

    tracker.profiles.push(constant_profile(&voice_a, 100)); // 0
    tracker.profiles.push(constant_profile(&voice_b, 100)); // 1
    tracker.profiles.push(constant_profile(&voice_a_dup, 80)); // 2 -> merges with 0
    tracker.profiles.push(constant_profile(&short_a, 20)); // 3 -> too short to merge
    tracker.global_speech = constant_profile(&bg_frame, 300);

    let remap = tracker.episode_merge_map();
    assert_eq!(remap, vec![0, 1, 0, 3]);

    let mut t = Transcript {
      utterances: vec![
        Utterance { speaker: Some(0), start_ms: 0, end_ms: 1000, text: "a".into(), tokens: 0..0 },
        Utterance {
          speaker: Some(1),
          start_ms: 1000,
          end_ms: 2000,
          text: "b".into(),
          tokens: 0..0,
        },
        Utterance {
          speaker: Some(2),
          start_ms: 2000,
          end_ms: 3000,
          text: "a2".into(),
          tokens: 0..0,
        },
        Utterance {
          speaker: Some(3),
          start_ms: 3000,
          end_ms: 3200,
          text: "s".into(),
          tokens: 0..0,
        },
      ],
      events: vec![crate::AcousticEvent {
        start_ms: 2100,
        end_ms: 2400,
        speaker: Some(2),
        label: "laughter".into(),
      }],
      ..Default::default()
    };
    apply_speaker_map(&mut t, &remap);
    assert_eq!(
      t.utterances.iter().map(|u| u.speaker).collect::<Vec<_>>(),
      [Some(0), Some(1), Some(0), Some(2)]
    );
    assert_eq!(t.events[0].speaker, Some(0));
  }

  #[test]
  fn fallback_only_window_emits_unattributed_utterance() {
    let mut last_fallback = None;
    let piece = finish_window_transcript(
      &[],
      true,
      "  Plain fallback speech.  ",
      &mut last_fallback,
      Some("en".into()),
      45_000,
      90_000,
    );
    assert_eq!(piece.text, "Plain fallback speech.");
    assert!(piece.tokens.is_empty());
    assert_eq!(
      piece.utterances,
      [Utterance {
        speaker: None,
        start_ms: 45_000,
        end_ms: 90_000,
        text: "Plain fallback speech.".into(),
        tokens: 0..0,
      }]
    );
    assert_eq!(last_fallback.as_deref(), Some("Plain fallback speech."));

    // Unstructured artifact drops cleanly and clears overlap state.
    let artifact = finish_window_transcript(
      &[],
      true,
      "I'm sorry, I can't assist with that.",
      &mut last_fallback,
      None,
      90_000,
      120_000,
    );
    assert!(artifact.text.is_empty());
    assert!(artifact.utterances.is_empty());
    assert_eq!(last_fallback, None);
  }

  #[test]
  fn mixed_window_preserves_rescued_segment_and_fallback_utterance() {
    let rescued = [gseg(43_800, 46_400, 1, "Straddling utterance.")];
    let mut last_fallback = Some("previous words".to_string());
    let piece = finish_window_transcript(
      &rescued,
      true,
      "previous words and fallback tail",
      &mut last_fallback,
      Some("en".into()),
      45_000,
      95_000,
    );
    assert_eq!(piece.text, "Straddling utterance. and fallback tail");
    assert_eq!(piece.tokens.len(), 1);
    assert_eq!(piece.tokens[0].piece, "Straddling utterance.");
    assert_eq!(piece.utterances.len(), 2);
    assert_eq!(piece.utterances[0].speaker, Some(0));
    assert_eq!(piece.utterances[0].tokens, 0..1);
    assert_eq!(
      piece.utterances[1],
      Utterance {
        speaker: None,
        start_ms: 45_000,
        end_ms: 95_000,
        text: "and fallback tail".into(),
        tokens: 1..1,
      }
    );

    // Appending after an earlier window keeps every utterance's token range valid.
    let mut out = to_transcript(&[gseg(1_000, 3_000, 2, "Opening.")], Some("en".into()));
    crate::split::append(&mut out, piece, true);
    assert_eq!(out.tokens.len(), 2);
    assert_eq!(out.utterances.len(), 3);
    assert_eq!(out.utterances[1].tokens, 1..2);
    assert_eq!(out.utterances[2].tokens, 2..2);
    assert!(out.tokens.get(out.utterances[2].tokens.clone()).is_some_and(<[_]>::is_empty));
  }

  #[test]
  fn sort_transcript_reorders_cross_window_utterances_and_tokens() {
    let mut out = to_transcript(&[gseg(59_200, 60_600, 1, "Tail of win 0.")], Some("en".into()));
    let next = to_transcript(
      &[gseg(58_900, 61_300, 2, "Start of win 1."), gseg(61_500, 62_000, 1, "After cut.")],
      Some("en".into()),
    );
    crate::split::append(&mut out, next, true);
    sort_transcript(&mut out);

    let spans: Vec<(u32, u32)> = out.utterances.iter().map(|u| (u.start_ms, u.end_ms)).collect();
    assert_eq!(spans, [(58_900, 61_300), (59_200, 60_600), (61_500, 62_000)]);
    assert_eq!(out.text, "Start of win 1. Tail of win 0. After cut.");
    assert_eq!(
      out.tokens.iter().map(|t| t.piece.as_str()).collect::<Vec<_>>(),
      ["Start of win 1.", " Tail of win 0.", " After cut.",]
    );
    assert_eq!(
      out.utterances.iter().map(|u| u.tokens.clone()).collect::<Vec<_>>(),
      [0..1, 1..2, 2..3]
    );
  }

  fn naive_window_mel_profiles(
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
    for (idx, seg) in segments.iter().enumerate() {
      if seg.end_ms <= seg.start_ms {
        continue;
      }
      let f0 = (seg.start_ms as usize / 10).min(total_frames);
      let f1 = (seg.end_ms as usize / 10).min(total_frames);
      let prof = profiles.entry(seg.speaker).or_insert_with(|| MelProfile::new(mels));
      for f in f0..f1 {
        let ms = (f * 10) as u32;
        let overlaps_other = segments.iter().enumerate().any(|(j, other)| {
          j != idx && other.speaker != seg.speaker && other.start_ms <= ms && ms < other.end_ms
        });
        if overlaps_other {
          continue;
        }
        let chunk = f / mel_frames_per_chunk;
        let local_f = f % mel_frames_per_chunk;
        let off = (chunk * mel_frames_per_chunk + local_f) * mels;
        if off + mels <= mel_all.len() {
          let frame = &mel_all[off..off + mels];
          prof.add_frame(frame);
          speech_mean.add_frame(frame);
        }
      }
    }
    (profiles, speech_mean)
  }

  fn assert_profiles_eq(
    got: &(HashMap<LocalSpeaker, MelProfile>, MelProfile),
    want: &(HashMap<LocalSpeaker, MelProfile>, MelProfile),
  ) {
    assert_eq!(got.0.len(), want.0.len());
    for (spk, wp) in &want.0 {
      let gp = &got.0[spk];
      assert_eq!(gp.frames, wp.frames, "frame count mismatch for speaker {}", spk.0);
      assert_eq!(gp.sum, wp.sum, "sum mismatch for speaker {}", spk.0);
    }
    assert_eq!(got.1.frames, want.1.frames, "speech mean frame count mismatch");
    assert_eq!(got.1.sum, want.1.sum, "speech mean sum mismatch");
  }

  #[test]
  fn window_mel_profiles_matches_naive_across_overlap_cases() {
    let mels = 4;
    let total_frames = 40;
    let mel_frames_per_chunk = 16;
    let mel_all: Vec<f32> =
      (0..total_frames * mels).map(|i| (i as f32) * 0.25 + (i % mels) as f32).collect();

    let cases: &[(&str, Vec<Segment>)] = &[
      ("empty", vec![]),
      ("zero_and_inverted", vec![seg(100, 100, 1, "zero"), seg(200, 150, 2, "inv")]),
      (
        "touching_boundaries",
        vec![
          seg(0, 100, 1, "a"),
          seg(100, 200, 2, "b"),
          seg(200, 300, 1, "c"),
          seg(300, 400, 3, "d"),
        ],
      ),
      (
        "nested_cross_speaker",
        vec![
          seg(0, 300, 1, "outer"),
          seg(50, 120, 2, "inner1"),
          seg(120, 180, 3, "inner2"),
          seg(80, 150, 2, "three_way"),
        ],
      ),
      (
        "same_speaker_overlapping",
        vec![
          seg(20, 120, 1, "a1"),
          seg(60, 160, 1, "a2"),
          seg(100, 140, 2, "b"),
          seg(140, 200, 1, "a3"),
        ],
      ),
      (
        "non_10ms_aligned_boundaries",
        vec![
          seg(0, 1, 2, "tiny_at_0"),
          seg(0, 120, 1, "a"),
          seg(101, 109, 3, "between_frames"),
          seg(101, 110, 4, "ends_at_110"),
          seg(101, 111, 5, "covers_110"),
          seg(99, 101, 6, "covers_100"),
          seg(150, 450, 1, "past_end"),
          seg(250, 350, 2, "fully_covered_check"),
          seg(250, 350, 3, "fully_covered_peer"),
        ],
      ),
      ("single_speaker_all_overlapped_keeps_key", vec![seg(50, 100, 1, "a"), seg(50, 100, 2, "b")]),
    ];

    for (name, segs) in cases {
      let got = window_mel_profiles(segs, &mel_all, mel_frames_per_chunk, mels);
      let want = naive_window_mel_profiles(segs, &mel_all, mel_frames_per_chunk, mels);
      assert_profiles_eq(&got, &want);
      assert!(!name.is_empty());
    }

    assert_profiles_eq(
      &window_mel_profiles(&cases[2].1, &mel_all, mel_frames_per_chunk, 0),
      &naive_window_mel_profiles(&cases[2].1, &mel_all, mel_frames_per_chunk, 0),
    );
    assert_profiles_eq(
      &window_mel_profiles(&cases[2].1, &[], mel_frames_per_chunk, mels),
      &naive_window_mel_profiles(&cases[2].1, &[], mel_frames_per_chunk, mels),
    );
  }

  fn naive_text_similarity(a: &str, b: &str) -> f64 {
    let norm = |s: &str| -> Vec<String> {
      let mut out = Vec::new();
      let mut cur = String::new();
      for ch in s.chars() {
        if ch.is_alphanumeric() {
          if ch as u32 >= 0x3000 {
            if !cur.is_empty() {
              out.push(std::mem::take(&mut cur));
            }
            out.push(ch.to_string());
          } else {
            for lc in ch.to_lowercase() {
              cur.push(lc);
            }
          }
        } else if !cur.is_empty() {
          out.push(std::mem::take(&mut cur));
        }
      }
      if !cur.is_empty() {
        out.push(cur);
      }
      out
    };
    let ta = norm(a);
    let tb = norm(b);
    if ta.is_empty() || tb.is_empty() {
      return 0.0;
    }
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for t in &ta {
      *counts.entry(t.as_str()).or_insert(0) += 1;
    }
    let mut common = 0usize;
    for t in &tb {
      if let Some(c) = counts.get_mut(t.as_str())
        && *c > 0
      {
        *c -= 1;
        common += 1;
      }
    }
    let denom = (ta.len() + tb.len()) as f64;
    (2 * common) as f64 / denom
  }

  #[test]
  fn text_similarity_handles_scripts_case_punct_and_duplicates() {
    let cases: &[(&str, &str, f64)] = &[
      ("", "hello", 0.0),
      ("!!! ... ---", "hello", 0.0),
      ("hello, world!", "HELLO World.", 1.0),
      ("Hello world", "hello there friend", 2.0 / 5.0),
      ("go go stop", "go stop stop", 4.0 / 6.0),
      ("a a", "a", 2.0 / 3.0),
      ("Привет, мир!", "ПРИВЕТ МИР", 1.0),
      ("Добрый день, коллеги.", "Добрый вечер, коллеги!", 4.0 / 6.0),
      ("你好世界。", "你好！世界", 1.0),
      ("hello你好world", "HELLO 你 好", 6.0 / 7.0),
      ("Café résumé", "CAFÉ RÉSUMÉ", 1.0),
      ("İstanbul", "İstanbul", 1.0),
      ("İstanbul", "i\u{0307}stanbul", 0.0),
      ("Straße", "STRASSE", 0.0),
      ("ẞ", "ß", 1.0),
      ("alpha, beta; gamma", "delta epsilon", 0.0),
    ];

    let mut scratch = TextSimScratch::default();
    for &(a, b, expected) in cases {
      let ab = text_similarity(a, b);
      let ba = text_similarity(b, a);
      let reused = text_similarity_with(a, b, &mut scratch);
      let naive = naive_text_similarity(a, b);
      assert!((ab - expected).abs() < 1e-12, "{a:?} vs {b:?}: got {ab}, expected {expected}");
      assert!((ba - expected).abs() < 1e-12, "{b:?} vs {a:?}: got {ba}, expected {expected}");
      assert!((ab - naive).abs() < 1e-12, "{a:?} vs {b:?}: got {ab}, naive {naive}");
      assert!(
        (reused - expected).abs() < 1e-12,
        "reused scratch {a:?} vs {b:?}: got {reused}, expected {expected}"
      );
    }
  }

  #[test]
  fn window_geometry_preserves_path_minimums() {
    // `plan_windows` keeps a 1_000 ms floor while `Stream` keeps `MIN_MS` (5_000 ms).
    let plan_tiny = WindowGeometry::new(2_000, 1_000);
    assert_eq!(plan_tiny.window_ms, 2_000);
    assert_eq!(plan_tiny.base_ms, 1_500); // overlap = min(10_000, 500) = 500
    assert_eq!(plan_tiny.base_max, 1_500 * 16);
    assert_eq!(plan_tiny.half, (250 * 16 / HOP) * HOP);
    assert_eq!(plan_tiny.window_samples(), 2_000 * 16);

    let plan_floor = WindowGeometry::new(500, 1_000);
    assert_eq!(plan_floor.base_ms, 1_000);
    assert_eq!(plan_floor.base_max, 1_000 * 16);

    let stream_floor = WindowGeometry::new(2_000, MIN_MS);
    assert_eq!(stream_floor.base_ms, MIN_MS);
    assert_eq!(stream_floor.base_max, MIN_MS as usize * 16);
    assert_eq!(stream_floor.half, (250 * 16 / HOP) * HOP);

    let stream_60s = WindowGeometry::new(60_000, MIN_MS);
    assert_eq!(stream_60s.base_ms, 50_000);
    assert_eq!(stream_60s.base_max, 50_000 * 16);
    assert_eq!(stream_60s.half, (5_000 * 16 / HOP) * HOP);
  }

  #[test]
  fn stream_window_resolves_once_past_default_window() {
    let default_samples = super::super::WINDOW_MS as usize * 16;
    let mut undecided = StreamWindow::new(super::super::WINDOW_MS, true);
    assert_eq!(undecided.geom().window_ms, super::super::WINDOW_MS);
    assert_eq!(undecided.resolve(default_samples), (true, false));
    assert!(matches!(undecided, StreamWindow::Undecided(_)));

    assert_eq!(undecided.resolve(default_samples + 1), (false, true));
    assert_eq!(
      undecided,
      StreamWindow::Fixed(WindowGeometry::new(super::super::GPU_LONG_WINDOW_MS, MIN_MS))
    );
    assert_eq!(undecided.resolve(default_samples * 2), (false, false));

    let mut fixed = StreamWindow::new(60_000, false);
    assert_eq!(fixed.geom().window_ms, 60_000);
    assert_eq!(fixed.resolve(1_000), (false, false));
    assert_eq!(fixed.geom().window_ms, 60_000);
  }

  #[test]
  fn stitcher_overlap_reconciles_dedups_and_captures_clean_reservoir_spans() {
    let voice_a = [0.9f32, -0.5, 0.4, -0.2];
    let voice_b = [-0.6f32, 0.8, -0.3, 0.5];
    let bg = [0.15f32, 0.15, 0.05, 0.15];
    let buf: Vec<f32> = (0..(60_000 * 16)).map(|i| i as f32 * 0.0001).collect();

    let mut stitch = Stitcher::with_reservoir(4, Some("en".into()), true);
    let p0 = WindowProfiles {
      local: HashMap::from([
        (LocalSpeaker(1), constant_profile(&voice_a, 80)),
        (LocalSpeaker(2), constant_profile(&voice_b, 80)),
      ]),
      speech: constant_profile(&bg, 160),
    };
    let piece0 = stitch.window(
      Placement::Overlap {
        win_start_ms: 0,
        win_end_ms: 50_000,
        cut_left_ms: None,
        cut_right_ms: Some(45_000),
        audio: Some((&buf, 0)),
      },
      String::new(),
      vec![
        seg(1_000, 4_000, 1, "Opening line."),
        seg(42_000, 44_500, 1, "Handing over now."),
        seg(44_700, 48_000, 2, "Taking the floor."),
      ],
      p0,
    );
    assert_eq!(piece0.utterances.len(), 2);

    // Window 1 starts at 40_000 ms (overlap 40_000..50_000) with permuted local speaker IDs.
    let p1 = WindowProfiles {
      local: HashMap::from([
        (LocalSpeaker(2), constant_profile(&voice_a, 80)),
        (LocalSpeaker(1), constant_profile(&voice_b, 80)),
      ]),
      speech: constant_profile(&bg, 160),
    };
    let piece1 = stitch.window(
      Placement::Overlap {
        win_start_ms: 40_000,
        win_end_ms: 60_000,
        cut_left_ms: Some(45_000),
        cut_right_ms: None,
        audio: Some((&buf, 0)),
      },
      String::new(),
      vec![
        seg(2_100, 4_600, 2, "Handing over now."),
        seg(4_650, 8_100, 1, "Taking the floor."),
        seg(10_000, 13_000, 1, "Second turn."),
      ],
      p1,
    );
    assert_eq!(piece1.utterances.len(), 2);
    assert_eq!(piece1.utterances[0].speaker, Some(1));
    assert_eq!(piece1.utterances[1].speaker, Some(1));

    let (transcript, reservoir) = stitch.finish_with_reservoir();
    assert_eq!(transcript.utterances.len(), 4);
    assert_eq!(
      transcript.utterances.iter().map(|u| u.speaker).collect::<Vec<_>>(),
      [Some(0), Some(0), Some(1), Some(1)]
    );
    let reservoir = reservoir.expect("reservoir enabled");
    let clips = reservoir.build_clips(2);
    assert_eq!(clips[0].clean_ms, 5_500);
    assert_eq!(clips[1].clean_ms, 6_000);
  }

  #[test]
  fn stitcher_pieces_maps_spans_without_overlap_dedup_or_fallback_trim() {
    let voice_a = [0.9f32, -0.5, 0.4, -0.2];
    let voice_b = [-0.6f32, 0.8, -0.3, 0.5];
    let bg = [0.15f32, 0.15, 0.05, 0.15];

    let mut stitch = Stitcher::new(4, Some("en".into()));

    // Piece 0 has two disjoint speech ranges (0..2s and 10..12s). Local span 1..3s maps to
    // 1..2s + 10..11s => global 1_000..11_000.
    let r0 = [0..32_000, 160_000..192_000];
    let p0 = WindowProfiles {
      local: HashMap::from([(LocalSpeaker(1), constant_profile(&voice_a, 80))]),
      speech: constant_profile(&bg, 80),
    };
    let piece0 = stitch.window(
      Placement::Pieces { ranges: &r0 },
      String::new(),
      vec![seg(1_000, 3_000, 1, "Across gap.")],
      p0,
    );
    assert_eq!(piece0.utterances.len(), 1);
    assert_eq!(piece0.utterances[0].start_ms, 1_000);
    assert_eq!(piece0.utterances[0].end_ms, 11_000);
    assert_eq!(piece0.utterances[0].speaker, Some(0));

    // Piece 1 has fallback text, followed by Piece 2 with matching leading words: disjoint VAD
    // pieces must NOT trim words from each other's fallback text.
    let r1 = 320_000..352_000;
    let fb1 = stitch.window(
      Placement::Pieces { ranges: std::slice::from_ref(&r1) },
      "hello world".into(),
      Vec::new(),
      WindowProfiles::empty(4),
    );
    assert_eq!(fb1.text, "hello world");

    let r2 = 480_000..512_000;
    let fb2 = stitch.window(
      Placement::Pieces { ranges: std::slice::from_ref(&r2) },
      "world again".into(),
      Vec::new(),
      WindowProfiles::empty(4),
    );
    assert_eq!(fb2.text, "world again");

    // Piece 3 contains a distinct speaker returning as local S01; must get global S2 (index 1).
    let r3 = 640_000..688_000;
    let p3 = WindowProfiles {
      local: HashMap::from([(LocalSpeaker(1), constant_profile(&voice_b, 80))]),
      speech: constant_profile(&bg, 80),
    };
    let piece3 = stitch.window(
      Placement::Pieces { ranges: std::slice::from_ref(&r3) },
      String::new(),
      vec![seg(0, 2_000, 1, "New speaker.")],
      p3,
    );
    assert_eq!(piece3.utterances[0].speaker, Some(1));
    assert_eq!(piece3.utterances[0].start_ms, 40_000);
    assert_eq!(piece3.utterances[0].end_ms, 42_000);

    let out = stitch.finish();
    assert_eq!(out.utterances.len(), 4);
    assert_eq!(out.utterances[0].text, "Across gap.");
    assert_eq!(out.utterances[1].text, "hello world");
    assert_eq!(out.utterances[2].text, "world again");
    assert_eq!(out.utterances[3].text, "New speaker.");
    assert_eq!(out.utterances[3].speaker, Some(1));
  }

  #[test]
  fn stitcher_window_count_matches_window_and_appended_tokens() {
    let voice_a = [0.9f32, -0.5, 0.4, -0.2];
    let voice_b = [-0.6f32, 0.8, -0.3, 0.5];
    let bg = [0.15f32, 0.15, 0.05, 0.15];

    let mut s_win = Stitcher::new(4, Some("en".into()));
    let mut s_cnt = Stitcher::new(4, Some("en".into()));

    let mk_p0 = || WindowProfiles {
      local: HashMap::from([
        (LocalSpeaker(1), constant_profile(&voice_a, 80)),
        (LocalSpeaker(2), constant_profile(&voice_b, 80)),
      ]),
      speech: constant_profile(&bg, 160),
    };
    let segs0 = vec![
      seg(1_000, 4_000, 1, "Opening line."),
      seg(42_000, 44_500, 1, "Handing over."),
      seg(44_800, 48_000, 2, "Taking over."),
    ];
    let p0 = Placement::Overlap {
      win_start_ms: 0,
      win_end_ms: 50_000,
      cut_left_ms: None,
      cut_right_ms: Some(45_000),
      audio: None,
    };
    let piece0 = s_win.window(p0, String::new(), segs0.clone(), mk_p0());
    let p0_cnt = Placement::Overlap {
      win_start_ms: 0,
      win_end_ms: 50_000,
      cut_left_ms: None,
      cut_right_ms: Some(45_000),
      audio: None,
    };
    let count0 = s_cnt.window_count(p0_cnt, String::new(), segs0, mk_p0());
    assert_eq!(count0, piece0.tokens.len());
    assert_eq!(count0, 2);

    let mk_p1 = || WindowProfiles {
      local: HashMap::from([
        (LocalSpeaker(2), constant_profile(&voice_a, 80)),
        (LocalSpeaker(1), constant_profile(&voice_b, 80)),
      ]),
      speech: constant_profile(&bg, 160),
    };
    let segs1 = vec![
      seg(2_100, 4_550, 2, "Handing over."),
      seg(4_700, 8_100, 1, "Taking over."),
      seg(9_000, 11_000, 1, "Follow up."),
    ];
    let piece1 = s_win.window(
      Placement::Overlap {
        win_start_ms: 40_000,
        win_end_ms: 60_000,
        cut_left_ms: Some(45_000),
        cut_right_ms: Some(55_000),
        audio: None,
      },
      String::new(),
      segs1.clone(),
      mk_p1(),
    );
    let count1 = s_cnt.window_count(
      Placement::Overlap {
        win_start_ms: 40_000,
        win_end_ms: 60_000,
        cut_left_ms: Some(45_000),
        cut_right_ms: Some(55_000),
        audio: None,
      },
      String::new(),
      segs1,
      mk_p1(),
    );
    assert_eq!(count1, piece1.tokens.len());
    assert_eq!(count1, 2);

    let piece2 = s_win.window(
      Placement::Overlap {
        win_start_ms: 50_000,
        win_end_ms: 65_000,
        cut_left_ms: Some(55_000),
        cut_right_ms: None,
        audio: None,
      },
      "Fallback tail words.".into(),
      Vec::new(),
      WindowProfiles::empty(4),
    );
    let count2 = s_cnt.window_count(
      Placement::Overlap {
        win_start_ms: 50_000,
        win_end_ms: 65_000,
        cut_left_ms: Some(55_000),
        cut_right_ms: None,
        audio: None,
      },
      "Fallback tail words.".into(),
      Vec::new(),
      WindowProfiles::empty(4),
    );
    assert_eq!(count2, piece2.tokens.len());
    assert_eq!(count2, 0);

    let t_win = s_win.finish();
    let t_cnt = s_cnt.finish();
    assert_eq!(t_cnt.text, t_win.text);
    assert_eq!(t_cnt.language, t_win.language);
    assert_eq!(t_cnt.tokens, t_win.tokens);
    assert_eq!(t_cnt.utterances, t_win.utterances);
    assert_eq!(t_cnt.events, t_win.events);
  }

  #[test]
  fn sort_transcript_preserves_ties_events_fallback_and_language() {
    let mut out = to_transcript(&[gseg(5_000, 6_000, 1, "Late.")], Some("en".into()));
    let mut tie = to_transcript(
      &[gseg(2_000, 3_000, 2, "First tie."), gseg(2_000, 3_000, 1, "Second tie.")],
      None,
    );
    append_fallback(&mut tie, "Fallback.", 1_000, 1_500);
    tie.events = vec![
      crate::AcousticEvent { start_ms: 4_000, end_ms: 4_500, speaker: Some(0), label: "b".into() },
      crate::AcousticEvent { start_ms: 1_000, end_ms: 1_200, speaker: Some(1), label: "a".into() },
    ];
    crate::split::append(&mut out, tie, true);
    sort_transcript(&mut out);

    assert_eq!(out.language.as_deref(), Some("en"));
    assert_eq!(out.text, "Fallback. First tie. Second tie. Late.");
    assert_eq!(
      out.utterances.iter().map(|u| u.text.as_str()).collect::<Vec<_>>(),
      ["Fallback.", "First tie.", "Second tie.", "Late."]
    );
    assert_eq!(
      out.utterances.iter().map(|u| u.tokens.clone()).collect::<Vec<_>>(),
      [0..0, 0..1, 1..2, 2..3]
    );
    assert_eq!(
      out.tokens.iter().map(|t| t.piece.as_str()).collect::<Vec<_>>(),
      [" First tie.", " Second tie.", " Late."]
    );
    assert_eq!(out.events.iter().map(|e| e.label.as_str()).collect::<Vec<_>>(), ["a", "b"]);
  }
}
