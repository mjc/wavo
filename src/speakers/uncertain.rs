// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Internal detection of overlapping and uncertain retry intervals from diarizer turns and
//! transcript timings without reducing concurrent activity to a single speaker.

use std::collections::BTreeMap;
use std::ops::{BitOr, BitOrAssign};

use crate::error::{Result, bail};
use crate::{Transcript, Turn};

/// Typed bitmask of reasons a passage was flagged for retry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct UncertaintyReasons(u8);

impl UncertaintyReasons {
  pub(crate) const NONE: Self = Self(0);
  pub(crate) const OVERLAP: Self = Self(1 << 0);
  pub(crate) const WEAK_TIMING: Self = Self(1 << 1);
  pub(crate) const SPEECH_GAP: Self = Self(1 << 2);
  pub(crate) const LOW_CONFIDENCE: Self = Self(1 << 3);

  pub(crate) const fn is_empty(self) -> bool {
    self.0 == 0
  }

  pub(crate) const fn contains(self, other: Self) -> bool {
    (self.0 & other.0) == other.0
  }

  pub(crate) const fn union(self, other: Self) -> Self {
    Self(self.0 | other.0)
  }

  pub(crate) const fn bits(self) -> u8 {
    self.0
  }
}

impl BitOr for UncertaintyReasons {
  type Output = Self;

  fn bitor(self, rhs: Self) -> Self::Output {
    self.union(rhs)
  }
}

impl BitOrAssign for UncertaintyReasons {
  fn bitor_assign(&mut self, rhs: Self) {
    *self = self.union(rhs);
  }
}

/// Diarizer turn paired with an optional confidence score in `[0.0, 1.0]`.
/// `None` is neutral (neither low nor high evidence).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ScoredTurn {
  pub(crate) turn: Turn,
  pub(crate) confidence: Option<f32>,
}

impl From<Turn> for ScoredTurn {
  fn from(turn: Turn) -> Self {
    Self { turn, confidence: None }
  }
}

/// Transcript unit (word or utterance) with optional confidence score in `[0.0, 1.0]`.
/// `None` is neutral (neither low nor high evidence).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TimedUnit {
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  pub(crate) text_len: usize,
  pub(crate) confidence: Option<f32>,
}

/// Half-open span `[start_ms, end_ms)` with the sorted, deduplicated speakers active in it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ActiveSpan {
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  pub(crate) speakers: Vec<u32>,
}

impl ActiveSpan {
  pub(crate) const fn duration_ms(&self) -> u32 {
    self.end_ms.saturating_sub(self.start_ms)
  }
}

/// All diarizer evidence overlapping a word span before reducing it to one speaker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WordTurnEvidence {
  pub(crate) primary: Option<u32>,
  pub(crate) speaker_overlaps: Vec<(u32, u32)>,
  pub(crate) concurrent: Vec<ActiveSpan>,
}

/// Bounded retry interval in original recording milliseconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RetryInterval {
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  pub(crate) reasons: UncertaintyReasons,
  pub(crate) speakers: Vec<u32>,
}

impl RetryInterval {
  pub(crate) const fn duration_ms(&self) -> u32 {
    self.end_ms.saturating_sub(self.start_ms)
  }
}

/// Thresholds and interval bounds for uncertain-passage detection.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct UncertaintyConfig {
  /// Minimum continuous multi-speaker duration (ms) before flagging `OVERLAP`.
  pub(crate) min_overlap_ms: u32,
  /// Soft per-frame probability threshold in `(0.0, 1.0)` used by `detect_overlap_from_probs`.
  pub(crate) overlap_prob_threshold: f32,
  /// Minimum duration (ms) of an uncovered diarizer turn before flagging `SPEECH_GAP`.
  pub(crate) min_uncovered_turn_ms: u32,
  /// Minimum internal gap (ms) inside active diarizer speech without transcript text.
  pub(crate) min_speech_gap_ms: u32,
  /// Maximum gap (ms) between a transcript unit and the nearest turn before flagging `SPEECH_GAP`.
  pub(crate) max_word_turn_gap_ms: u32,
  /// Units longer than both `max_unit_ms` and `text_len * max_ms_per_char` flag `WEAK_TIMING`.
  pub(crate) max_unit_ms: u32,
  /// Per-character duration ceiling (ms) paired with `max_unit_ms`.
  pub(crate) max_ms_per_char: u32,
  /// Threshold below which `Some(confidence)` flags `LOW_CONFIDENCE`. `None` is never flagged.
  pub(crate) min_confidence: f32,
  /// Symmetric padding (ms) added around each raw interval, clamped to `[0, audio_ms]`.
  pub(crate) pad_ms: u32,
  /// Maximum gap (ms) across which padded intervals coalesce (`0` merges touching/overlapping).
  pub(crate) coalesce_gap_ms: u32,
  /// Upper bound (ms) on any returned retry interval; longer spans split without losing coverage.
  pub(crate) max_interval_ms: u32,
}

impl Default for UncertaintyConfig {
  fn default() -> Self {
    Self {
      min_overlap_ms: 100,
      overlap_prob_threshold: 0.30,
      min_uncovered_turn_ms: 200,
      min_speech_gap_ms: 1_000,
      max_word_turn_gap_ms: 160,
      max_unit_ms: 3_000,
      max_ms_per_char: 500,
      min_confidence: 0.6,
      pad_ms: 250,
      coalesce_gap_ms: 0,
      max_interval_ms: 15_000,
    }
  }
}

#[derive(Debug, Clone)]
struct RawInterval {
  start_ms: u32,
  end_ms: u32,
  reasons: UncertaintyReasons,
  speakers: Vec<u32>,
}

/// Disjoint half-open spans covering all valid (`end_ms > start_ms`) turns without dropping
/// simultaneous speakers or allocating by speaker ID magnitude.
pub(crate) fn active_spans(turns: &[Turn]) -> Vec<ActiveSpan> {
  // Ends (0) sort before starts (1) so touching alternating turns do not create overlap.
  let mut events: Vec<(u32, u8, u32)> = Vec::with_capacity(turns.len().saturating_mul(2));
  for t in turns {
    if t.end_ms > t.start_ms {
      events.push((t.start_ms, 1, t.speaker));
      events.push((t.end_ms, 0, t.speaker));
    }
  }
  events.sort_unstable();

  let mut active: BTreeMap<u32, usize> = BTreeMap::new();
  let mut out: Vec<ActiveSpan> = Vec::new();
  let mut idx = 0;
  let mut prev_ms = 0;

  while idx < events.len() {
    let at_ms = events[idx].0;
    if !active.is_empty() && at_ms > prev_ms {
      let speakers: Vec<u32> = active.keys().copied().collect();
      match out.last_mut() {
        Some(last) if last.end_ms == prev_ms && last.speakers == speakers => last.end_ms = at_ms,
        _ => out.push(ActiveSpan { start_ms: prev_ms, end_ms: at_ms, speakers }),
      }
    }

    while idx < events.len() && events[idx].0 == at_ms {
      let (_, kind, speaker) = events[idx];
      if kind == 1 {
        *active.entry(speaker).or_insert(0) += 1;
      } else if let Some(count) = active.get_mut(&speaker) {
        if *count <= 1 {
          active.remove(&speaker);
        } else {
          *count -= 1;
        }
      }
      idx += 1;
    }
    prev_ms = at_ms;
  }

  out
}

/// Maximal continuous spans where at least two distinct speakers talk simultaneously for at least
/// `min_overlap_ms` (or any positive duration when `min_overlap_ms == 0`).
pub(crate) fn concurrent_overlaps(turns: &[Turn], min_overlap_ms: u32) -> Vec<ActiveSpan> {
  let runs = concurrent_overlap_runs(turns, min_overlap_ms);
  runs
    .into_iter()
    .filter_map(|run| {
      let mut iter = run.into_iter();
      let mut merged = iter.next()?;
      for span in iter {
        merged.end_ms = span.end_ms;
        merged.speakers.extend(span.speakers);
      }
      merged.speakers.sort_unstable();
      merged.speakers.dedup();
      Some(merged)
    })
    .collect()
}

/// Groups touching multi-speaker active spans whose combined duration meets `min_overlap_ms`,
/// keeping per-sub-span speaker sets intact so split retry chunks retain exact speakers.
fn concurrent_overlap_runs(turns: &[Turn], min_overlap_ms: u32) -> Vec<Vec<ActiveSpan>> {
  overlap_runs_from_spans(active_spans(turns), min_overlap_ms)
}

fn overlap_runs_from_spans(spans: Vec<ActiveSpan>, min_overlap_ms: u32) -> Vec<Vec<ActiveSpan>> {
  let min_len = min_overlap_ms.max(1);
  let mut runs: Vec<Vec<ActiveSpan>> = Vec::new();
  for span in spans {
    if span.speakers.len() < 2 {
      continue;
    }
    match runs.last_mut() {
      Some(last_run) if last_run.last().is_some_and(|s| s.end_ms == span.start_ms) => {
        last_run.push(span);
      }
      _ => runs.push(vec![span]),
    }
  }
  runs.retain(|run| {
    let start = run.first().map_or(0, |s| s.start_ms);
    let end = run.last().map_or(0, |s| s.end_ms);
    end.saturating_sub(start) >= min_len
  });
  runs
}

/// Converts row-major soft diarizer frame probabilities `[frames * speakers]` into disjoint
/// half-open active spans. Non-finite probability entries are ignored (treated as inactive).
///
/// Fails if `speakers == 0`, `frame_ms == 0`, `probs.len()` is not divisible by `speakers`, or
/// `threshold` is not finite and strictly inside `(0.0, 1.0)`.
pub(crate) fn active_spans_from_probs(
  probs: &[f32],
  speakers: usize,
  frame_ms: u32,
  threshold: f32,
) -> Result<Vec<ActiveSpan>> {
  if speakers == 0 {
    bail!("speakers must be greater than zero");
  }
  if frame_ms == 0 {
    bail!("frame_ms must be greater than zero");
  }
  if !probs.len().is_multiple_of(speakers) {
    bail!("probability buffer length {} is not divisible by {speakers} speakers", probs.len());
  }
  if !threshold.is_finite() || threshold <= 0.0 || threshold >= 1.0 {
    bail!("overlap probability threshold must be finite and in (0.0, 1.0), got {threshold}");
  }

  let mut out: Vec<ActiveSpan> = Vec::new();
  let mut active: Vec<u32> = Vec::with_capacity(speakers);
  for (frame_idx, row) in probs.chunks_exact(speakers).enumerate() {
    active.clear();
    for (speaker, &p) in row.iter().enumerate() {
      if p.is_finite() && p >= threshold {
        active.push(speaker as u32);
      }
    }
    if active.is_empty() {
      continue;
    }

    let start_ms = frame_to_ms(frame_idx, frame_ms);
    let end_ms = frame_to_ms(frame_idx + 1, frame_ms);
    if end_ms <= start_ms {
      break;
    }

    match out.last_mut() {
      Some(last) if last.end_ms == start_ms && last.speakers == active => last.end_ms = end_ms,
      _ => out.push(ActiveSpan { start_ms, end_ms, speakers: active.clone() }),
    }
  }

  Ok(out)
}

/// Detects overlapping retry intervals directly from row-major soft diarizer probabilities
/// `[frames * speakers]` using `cfg.overlap_prob_threshold`, `cfg.min_overlap_ms`, and the shared
/// padding/coalescing/splitting logic.
///
/// Fails on the same validation errors as `active_spans_from_probs`.
pub(crate) fn detect_overlap_from_probs(
  probs: &[f32],
  speakers: usize,
  audio_ms: u32,
  frame_ms: u32,
  cfg: &UncertaintyConfig,
) -> Result<Vec<RetryInterval>> {
  let spans = active_spans_from_probs(probs, speakers, frame_ms, cfg.overlap_prob_threshold)?;
  if audio_ms == 0 {
    return Ok(Vec::new());
  }

  let clipped: Vec<ActiveSpan> = spans
    .into_iter()
    .filter_map(|mut span| {
      if span.start_ms >= audio_ms {
        return None;
      }
      span.end_ms = span.end_ms.min(audio_ms);
      (span.end_ms > span.start_ms).then_some(span)
    })
    .collect();

  let mut raw = Vec::new();
  for run in overlap_runs_from_spans(clipped, cfg.min_overlap_ms) {
    for overlap in run {
      raw.push(RawInterval {
        start_ms: overlap.start_ms,
        end_ms: overlap.end_ms,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: overlap.speakers,
      });
    }
  }

  Ok(finalize_intervals(raw, audio_ms, cfg))
}

fn frame_to_ms(frame_idx: usize, frame_ms: u32) -> u32 {
  (frame_idx as u64).saturating_mul(u64::from(frame_ms)).min(u64::from(u32::MAX)) as u32
}

/// Retains all per-speaker overlap totals and simultaneous multi-speaker spans intersecting
/// `start_ms..end_ms` alongside the single-speaker selection from `super::speaker_from_overlaps`.
pub(crate) fn word_evidence(turns: &[Turn], start_ms: u32, end_ms: u32) -> WordTurnEvidence {
  let speaker_overlaps = super::overlaps(turns, start_ms, end_ms);
  let primary = super::speaker_from_overlaps(turns, &speaker_overlaps, start_ms, end_ms);
  let concurrent = if end_ms > start_ms {
    let clipped: Vec<Turn> = turns
      .iter()
      .filter(|t| t.end_ms > t.start_ms && t.start_ms < end_ms && t.end_ms > start_ms)
      .map(|t| Turn {
        speaker: t.speaker,
        start_ms: t.start_ms.max(start_ms),
        end_ms: t.end_ms.min(end_ms),
      })
      .collect();
    active_spans(&clipped).into_iter().filter(|span| span.speakers.len() >= 2).collect()
  } else {
    Vec::new()
  };
  WordTurnEvidence { primary, speaker_overlaps, concurrent }
}

/// Detects overlapping and uncertain retry intervals from a `Transcript` and raw `Turn`s.
/// Missing confidence scores are treated as neutral (`None`).
pub(crate) fn detect_from_transcript(
  transcript: &Transcript,
  turns: &[Turn],
  audio_ms: u32,
  config: &UncertaintyConfig,
) -> Vec<RetryInterval> {
  if audio_ms == 0 {
    return Vec::new();
  }

  let mut raw_anomalies = Vec::new();
  let mut prev_start: Option<u32> = None;
  for tok in &transcript.tokens {
    if tok.start_ms > audio_ms {
      push_weak(&mut raw_anomalies, tail_span(audio_ms), Vec::new());
    }
    if let Some(prev) = prev_start
      && tok.start_ms < prev
    {
      push_weak(&mut raw_anomalies, point_span(tok.start_ms, audio_ms), Vec::new());
      push_weak(&mut raw_anomalies, point_span(prev, audio_ms), Vec::new());
    }
    prev_start = Some(tok.start_ms);
  }

  let units: Vec<TimedUnit> = if transcript.tokens.is_empty() && !transcript.utterances.is_empty() {
    transcript
      .utterances
      .iter()
      .map(|u| TimedUnit {
        start_ms: u.start_ms,
        end_ms: u.end_ms,
        text_len: u.text.chars().count(),
        confidence: None,
      })
      .collect()
  } else {
    transcript
      .words()
      .into_iter()
      .map(|w| TimedUnit {
        start_ms: w.start_ms,
        end_ms: w.end_ms,
        text_len: w.text.chars().count(),
        confidence: None,
      })
      .collect()
  };

  let scored_turns: Vec<ScoredTurn> = turns.iter().copied().map(ScoredTurn::from).collect();
  detect_inner(&units, &scored_turns, audio_ms, config, raw_anomalies)
}

/// Detects overlapping and uncertain retry intervals from timed units and scored diarizer turns.
/// `confidence: None` is always neutral (neither low nor high evidence).
pub(crate) fn detect_passages(
  units: &[TimedUnit],
  turns: &[ScoredTurn],
  audio_ms: u32,
  config: &UncertaintyConfig,
) -> Vec<RetryInterval> {
  if audio_ms == 0 {
    return Vec::new();
  }
  detect_inner(units, turns, audio_ms, config, Vec::new())
}

fn detect_inner(
  units: &[TimedUnit],
  turns: &[ScoredTurn],
  audio_ms: u32,
  config: &UncertaintyConfig,
  mut raw: Vec<RawInterval>,
) -> Vec<RetryInterval> {
  let valid_turns = collect_valid_turns(turns, audio_ms, config, &mut raw);
  let spans = active_spans(&valid_turns);
  let merged_speech = merge_ranges(spans.iter().map(|s| (s.start_ms, s.end_ms)));

  for run in concurrent_overlap_runs(&valid_turns, config.min_overlap_ms) {
    for overlap in run {
      raw.push(RawInterval {
        start_ms: overlap.start_ms,
        end_ms: overlap.end_ms,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: overlap.speakers,
      });
    }
  }

  let valid_units = collect_valid_units(units, audio_ms, config, &mut raw);
  let merged_units = merge_ranges(valid_units.iter().copied());

  flag_speech_gaps(
    &valid_turns,
    &spans,
    &merged_speech,
    &valid_units,
    &merged_units,
    config,
    &mut raw,
  );

  for item in &mut raw {
    if item.speakers.is_empty() {
      item.speakers = speakers_in_range(&spans, item.start_ms, item.end_ms);
    } else {
      item.speakers.sort_unstable();
      item.speakers.dedup();
    }
  }

  finalize_intervals(raw, audio_ms, config)
}

fn collect_valid_turns(
  turns: &[ScoredTurn],
  audio_ms: u32,
  config: &UncertaintyConfig,
  raw: &mut Vec<RawInterval>,
) -> Vec<Turn> {
  let mut valid = Vec::with_capacity(turns.len());
  for st in turns {
    let t = st.turn;
    let low_conf = is_low_confidence(st.confidence, config.min_confidence);
    if t.end_ms <= t.start_ms {
      let span = clamp_or_tail(t.start_ms.min(t.end_ms), t.start_ms.max(t.end_ms), audio_ms);
      let mut reasons = UncertaintyReasons::WEAK_TIMING;
      if low_conf {
        reasons |= UncertaintyReasons::LOW_CONFIDENCE;
      }
      raw.push(RawInterval {
        start_ms: span.0,
        end_ms: span.1,
        reasons,
        speakers: vec![t.speaker],
      });
      continue;
    }

    if t.end_ms > audio_ms {
      push_weak(raw, tail_span(audio_ms), vec![t.speaker]);
    }
    let start_ms = t.start_ms.min(audio_ms);
    let end_ms = t.end_ms.min(audio_ms);
    if end_ms <= start_ms {
      if low_conf {
        let span = tail_span(audio_ms);
        raw.push(RawInterval {
          start_ms: span.0,
          end_ms: span.1,
          reasons: UncertaintyReasons::LOW_CONFIDENCE,
          speakers: vec![t.speaker],
        });
      }
      continue;
    }

    if low_conf {
      raw.push(RawInterval {
        start_ms,
        end_ms,
        reasons: UncertaintyReasons::LOW_CONFIDENCE,
        speakers: vec![t.speaker],
      });
    }
    valid.push(Turn { speaker: t.speaker, start_ms, end_ms });
  }
  valid
}

fn collect_valid_units(
  units: &[TimedUnit],
  audio_ms: u32,
  config: &UncertaintyConfig,
  raw: &mut Vec<RawInterval>,
) -> Vec<(u32, u32)> {
  let mut valid: Vec<(u32, u32)> = Vec::with_capacity(units.len());
  let mut prev_start: Option<u32> = None;

  for u in units {
    let low_conf = is_low_confidence(u.confidence, config.min_confidence);
    if u.end_ms <= u.start_ms {
      let span = clamp_or_tail(u.start_ms.min(u.end_ms), u.start_ms.max(u.end_ms), audio_ms);
      let mut reasons = UncertaintyReasons::WEAK_TIMING;
      if low_conf {
        reasons |= UncertaintyReasons::LOW_CONFIDENCE;
      }
      raw.push(RawInterval { start_ms: span.0, end_ms: span.1, reasons, speakers: Vec::new() });
      continue;
    }

    if let Some(prev) = prev_start
      && u.start_ms < prev
    {
      push_weak(raw, clamp_or_tail(u.start_ms, u.end_ms, audio_ms), Vec::new());
      push_weak(raw, point_span(prev, audio_ms), Vec::new());
    }
    prev_start = Some(u.start_ms);

    if u.end_ms > audio_ms {
      push_weak(raw, tail_span(audio_ms), Vec::new());
    }
    let start_ms = u.start_ms.min(audio_ms);
    let end_ms = u.end_ms.min(audio_ms);
    if end_ms <= start_ms {
      if low_conf {
        let span = tail_span(audio_ms);
        raw.push(RawInterval {
          start_ms: span.0,
          end_ms: span.1,
          reasons: UncertaintyReasons::LOW_CONFIDENCE,
          speakers: Vec::new(),
        });
      }
      continue;
    }

    if u.text_len > 0 {
      let duration = end_ms - start_ms;
      let sparse_limit = (u.text_len as u32).saturating_mul(config.max_ms_per_char);
      if duration > config.max_unit_ms && duration > sparse_limit {
        push_weak(raw, (start_ms, end_ms), Vec::new());
      }
      valid.push((start_ms, end_ms));
    }

    if low_conf {
      raw.push(RawInterval {
        start_ms,
        end_ms,
        reasons: UncertaintyReasons::LOW_CONFIDENCE,
        speakers: Vec::new(),
      });
    }
  }

  // Flag runs of two or more units sharing the exact same start timestamp (segment-only or zeroed).
  let mut sorted = valid.clone();
  sorted.sort_unstable();
  let mut i = 0;
  while i < sorted.len() {
    let start = sorted[i].0;
    let mut max_end = sorted[i].1;
    let mut j = i + 1;
    while j < sorted.len() && sorted[j].0 == start {
      max_end = max_end.max(sorted[j].1);
      j += 1;
    }
    if j - i >= 2 {
      push_weak(raw, (start, max_end), Vec::new());
    }
    i = j;
  }

  valid
}

fn push_speech_gap_subspans(
  spans: &[ActiveSpan],
  start_ms: u32,
  end_ms: u32,
  raw: &mut Vec<RawInterval>,
) {
  let mut idx = spans.partition_point(|s| s.end_ms <= start_ms);
  while idx < spans.len() && spans[idx].start_ms < end_ms {
    let s = spans[idx].start_ms.max(start_ms);
    let e = spans[idx].end_ms.min(end_ms);
    if e > s {
      raw.push(RawInterval {
        start_ms: s,
        end_ms: e,
        reasons: UncertaintyReasons::SPEECH_GAP,
        speakers: spans[idx].speakers.clone(),
      });
    }
    idx += 1;
  }
}

fn flag_speech_gaps(
  valid_turns: &[Turn],
  spans: &[ActiveSpan],
  merged_speech: &[(u32, u32)],
  valid_units: &[(u32, u32)],
  merged_units: &[(u32, u32)],
  config: &UncertaintyConfig,
  raw: &mut Vec<RawInterval>,
) {
  let mut unaligned_non_overlapping = Vec::new();
  for &(us, ue) in valid_units {
    match nearest_gap(merged_speech, us, ue) {
      Some(0) => {}
      Some(gap) if gap <= config.max_word_turn_gap_ms => {
        unaligned_non_overlapping.push((us, ue));
      }
      None | Some(_) => {
        unaligned_non_overlapping.push((us, ue));
        raw.push(RawInterval {
          start_ms: us,
          end_ms: ue,
          reasons: UncertaintyReasons::SPEECH_GAP,
          speakers: Vec::new(),
        });
      }
    }
  }
  let shifted_units = merge_ranges(unaligned_non_overlapping.into_iter());

  // Standalone turns without any overlapping unit (or nearby unaligned unit) flag short dropped
  // replies.
  for t in valid_turns {
    if t.end_ms.saturating_sub(t.start_ms) < config.min_uncovered_turn_ms {
      continue;
    }
    if has_overlap(merged_units, t.start_ms, t.end_ms) {
      continue;
    }
    if nearest_gap(&shifted_units, t.start_ms, t.end_ms)
      .is_some_and(|gap| gap <= config.max_word_turn_gap_ms)
    {
      continue;
    }
    raw.push(RawInterval {
      start_ms: t.start_ms,
      end_ms: t.end_ms,
      reasons: UncertaintyReasons::SPEECH_GAP,
      speakers: vec![t.speaker],
    });
  }

  // Internal gaps inside active diarizer speech with no overlapping transcript unit.
  for &(ss, se) in merged_speech {
    let mut cursor = ss;
    let mut idx = merged_units.partition_point(|&(_, end)| end <= ss);
    while idx < merged_units.len() && merged_units[idx].0 < se {
      let (us, ue) = merged_units[idx];
      if us > cursor && us - cursor >= config.min_speech_gap_ms {
        push_speech_gap_subspans(spans, cursor, us, raw);
      }
      cursor = cursor.max(ue);
      if cursor >= se {
        break;
      }
      idx += 1;
    }
    if se > cursor && se - cursor >= config.min_speech_gap_ms {
      push_speech_gap_subspans(spans, cursor, se, raw);
    }
  }
}

fn finalize_intervals(
  raw: Vec<RawInterval>,
  audio_ms: u32,
  config: &UncertaintyConfig,
) -> Vec<RetryInterval> {
  let mut padded: Vec<RawInterval> = raw
    .into_iter()
    .filter_map(|mut r| {
      r.start_ms = r.start_ms.saturating_sub(config.pad_ms).min(audio_ms);
      r.end_ms = r.end_ms.saturating_add(config.pad_ms).min(audio_ms);
      (r.end_ms > r.start_ms).then_some(r)
    })
    .collect();
  if padded.is_empty() {
    return Vec::new();
  }
  padded.sort_unstable_by_key(|r| (r.start_ms, r.end_ms));

  let mut coalesced: Vec<(u32, u32)> = Vec::new();
  for r in &padded {
    match coalesced.last_mut() {
      Some(last) if r.start_ms <= last.1.saturating_add(config.coalesce_gap_ms) => {
        last.1 = last.1.max(r.end_ms);
      }
      _ => coalesced.push((r.start_ms, r.end_ms)),
    }
  }

  let max_len = config.max_interval_ms.max(1);
  let mut out = Vec::with_capacity(coalesced.len());
  let mut next_raw = 0usize;
  let mut active_raw: Vec<usize> = Vec::new();

  for (cs, ce) in coalesced {
    let total_len = ce - cs;
    let chunks = u64::from(total_len).div_ceil(u64::from(max_len));
    let base = u64::from(total_len) / chunks;
    let rem = u64::from(total_len) % chunks;

    let mut pos = cs;
    for chunk_idx in 0..chunks {
      let step = (base + u64::from(chunk_idx < rem)) as u32;
      let end = pos + step;

      active_raw.retain(|&i| padded[i].end_ms > pos);
      while next_raw < padded.len() && padded[next_raw].start_ms < end {
        if padded[next_raw].end_ms > pos {
          active_raw.push(next_raw);
        }
        next_raw += 1;
      }

      let mut reasons = UncertaintyReasons::NONE;
      let mut speakers = Vec::new();
      for &i in &active_raw {
        let r = &padded[i];
        if r.start_ms < end && r.end_ms > pos {
          reasons |= r.reasons;
          speakers.extend_from_slice(&r.speakers);
        }
      }
      speakers.sort_unstable();
      speakers.dedup();
      out.push(RetryInterval { start_ms: pos, end_ms: end, reasons, speakers });
      pos = end;
    }
  }

  out
}

fn is_low_confidence(confidence: Option<f32>, threshold: f32) -> bool {
  confidence.is_some_and(|score| !score.is_finite() || score < threshold)
}

fn push_weak(raw: &mut Vec<RawInterval>, span: (u32, u32), speakers: Vec<u32>) {
  raw.push(RawInterval {
    start_ms: span.0,
    end_ms: span.1,
    reasons: UncertaintyReasons::WEAK_TIMING,
    speakers,
  });
}

fn tail_span(audio_ms: u32) -> (u32, u32) {
  (audio_ms.saturating_sub(1), audio_ms)
}

fn point_span(ms: u32, audio_ms: u32) -> (u32, u32) {
  let start = ms.min(audio_ms.saturating_sub(1));
  (start, start.saturating_add(1).min(audio_ms))
}

fn clamp_or_tail(start_ms: u32, end_ms: u32, audio_ms: u32) -> (u32, u32) {
  let s = start_ms.min(audio_ms);
  let e = end_ms.min(audio_ms);
  if e > s { (s, e) } else { point_span(s, audio_ms) }
}

fn merge_ranges(ranges: impl Iterator<Item = (u32, u32)>) -> Vec<(u32, u32)> {
  let mut sorted: Vec<(u32, u32)> = ranges.filter(|&(s, e)| e > s).collect();
  if sorted.is_empty() {
    return Vec::new();
  }
  sorted.sort_unstable();
  let mut out: Vec<(u32, u32)> = Vec::with_capacity(sorted.len());
  for (s, e) in sorted {
    match out.last_mut() {
      Some(last) if s <= last.1 => last.1 = last.1.max(e),
      _ => out.push((s, e)),
    }
  }
  out
}

fn has_overlap(merged: &[(u32, u32)], start_ms: u32, end_ms: u32) -> bool {
  let idx = merged.partition_point(|&(_, end)| end <= start_ms);
  idx < merged.len() && merged[idx].0 < end_ms
}

fn nearest_gap(merged: &[(u32, u32)], start_ms: u32, end_ms: u32) -> Option<u32> {
  if merged.is_empty() {
    return None;
  }
  let idx = merged.partition_point(|&(_, end)| end <= start_ms);
  if idx < merged.len() && merged[idx].0 < end_ms {
    return Some(0);
  }
  let before = idx.checked_sub(1).map(|i| start_ms.saturating_sub(merged[i].1));
  let after = merged.get(idx).map(|&(s, _)| s.saturating_sub(end_ms));
  match (before, after) {
    (Some(b), Some(a)) => Some(b.min(a)),
    (Some(b), None) => Some(b),
    (None, Some(a)) => Some(a),
    (None, None) => None,
  }
}

fn speakers_in_range(spans: &[ActiveSpan], start_ms: u32, end_ms: u32) -> Vec<u32> {
  let mut out = Vec::new();
  let mut idx = spans.partition_point(|s| s.end_ms <= start_ms);
  while idx < spans.len() && spans[idx].start_ms < end_ms {
    out.extend_from_slice(&spans[idx].speakers);
    idx += 1;
  }
  out.sort_unstable();
  out.dedup();
  out
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::{Token, Utterance};

  fn turn(speaker: u32, start_ms: u32, end_ms: u32) -> Turn {
    Turn { speaker, start_ms, end_ms }
  }

  fn scored(speaker: u32, start_ms: u32, end_ms: u32, confidence: Option<f32>) -> ScoredTurn {
    ScoredTurn { turn: turn(speaker, start_ms, end_ms), confidence }
  }

  fn unit(start_ms: u32, end_ms: u32, text: &str, confidence: Option<f32>) -> TimedUnit {
    TimedUnit { start_ms, end_ms, text_len: text.chars().count(), confidence }
  }

  fn transcript(pieces: &[(&str, u32)]) -> Transcript {
    let tokens = pieces
      .iter()
      .map(|&(piece, start_ms)| Token { id: 0, piece: piece.to_string(), start_ms })
      .collect();
    Transcript { tokens, ..Default::default() }
  }

  #[test]
  fn rapid_alternating_speech_has_no_false_overlaps() {
    let cfg = UncertaintyConfig::default();
    let turns = [
      turn(0, 0, 300),
      turn(1, 300, 600),
      turn(0, 600, 900),
      turn(1, 900, 1200),
      turn(2, 1200, 1500),
      turn(0, 1500, 1800),
    ];
    let t = transcript(&[
      ("▁Yes", 40),
      ("▁No", 340),
      ("▁Wait", 640),
      ("▁Why", 940),
      ("▁Now", 1240),
      ("▁Fine", 1540),
    ]);
    assert!(concurrent_overlaps(&turns, 1).is_empty());
    assert!(detect_from_transcript(&t, &turns, 1800, &cfg).is_empty());

    // A word crossing a clean touching handover retains both speakers without flagging overlap.
    let ev = word_evidence(&turns, 250, 350);
    assert_eq!(ev.primary, Some(0));
    assert_eq!(ev.speaker_overlaps, [(0, 50), (1, 50)]);
    assert!(ev.concurrent.is_empty());
  }

  #[test]
  fn true_two_way_and_three_way_overlaps_retain_all_speakers() {
    let cfg = UncertaintyConfig::default();
    let turns = [
      turn(0, 0, 1200),
      turn(1, 400, 1400),
      turn(2, 700, 1000),
      turn(0, 2000, 2600),
      turn(0, 2100, 2500), // duplicate turn for the same speaker is not overlap
    ];
    let spans = active_spans(&turns);
    assert_eq!(
      spans,
      [
        ActiveSpan { start_ms: 0, end_ms: 400, speakers: vec![0] },
        ActiveSpan { start_ms: 400, end_ms: 700, speakers: vec![0, 1] },
        ActiveSpan { start_ms: 700, end_ms: 1000, speakers: vec![0, 1, 2] },
        ActiveSpan { start_ms: 1000, end_ms: 1200, speakers: vec![0, 1] },
        ActiveSpan { start_ms: 1200, end_ms: 1400, speakers: vec![1] },
        ActiveSpan { start_ms: 2000, end_ms: 2600, speakers: vec![0] },
      ]
    );
    assert_eq!(
      concurrent_overlaps(&turns, cfg.min_overlap_ms),
      [ActiveSpan { start_ms: 400, end_ms: 1200, speakers: vec![0, 1, 2] }]
    );
    assert_eq!(concurrent_overlaps(&turns, cfg.min_overlap_ms)[0].duration_ms(), 800);

    let ev = word_evidence(&turns, 500, 900);
    assert_eq!(ev.primary, Some(0));
    assert_eq!(ev.speaker_overlaps, [(0, 400), (1, 400), (2, 200)]);
    assert_eq!(
      ev.concurrent,
      [
        ActiveSpan { start_ms: 500, end_ms: 700, speakers: vec![0, 1] },
        ActiveSpan { start_ms: 700, end_ms: 900, speakers: vec![0, 1, 2] },
      ]
    );

    let units = [
      unit(0, 300, "Wait", None),
      unit(450, 750, "listen", None),
      unit(800, 1100, "please", None),
      unit(2050, 2450, "okay", None),
    ];
    let scored_turns: Vec<ScoredTurn> = turns.into_iter().map(ScoredTurn::from).collect();
    let got = detect_passages(&units, &scored_turns, 2600, &cfg);
    assert_eq!(
      got,
      [RetryInterval {
        start_ms: 150,
        end_ms: 1450,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1, 2],
      }]
    );
    assert_eq!(got[0].duration_ms(), 1300);
    assert!(UncertaintyReasons::NONE.is_empty());
    assert!(!got[0].reasons.is_empty());
    assert!(!got[0].reasons.contains(UncertaintyReasons::LOW_CONFIDENCE));
  }

  #[test]
  fn chained_short_overlaps_across_three_speakers_are_caught() {
    let turns = [turn(0, 0, 500), turn(1, 200, 260), turn(2, 260, 320)];
    assert_eq!(
      concurrent_overlaps(&turns, 100),
      [ActiveSpan { start_ms: 200, end_ms: 320, speakers: vec![0, 1, 2] }]
    );
  }

  #[test]
  fn crowd_noise_brief_blips_and_boundary_bleed_are_suppressed() {
    let cfg = UncertaintyConfig::default();
    let turns = [
      turn(0, 0, 1040),
      turn(1, 1000, 2000), // 40 ms boundary bleed
      turn(2, 2300, 2380), // 80 ms crowd blip with no words
      turn(3, 2600, 2660), // 60 ms isolated blip
      turn(0, 3000, 3800),
    ];
    let units = [
      unit(50, 350, "Hello", None),
      unit(550, 850, "there", None),
      unit(1050, 1350, "nice", None),
      unit(1550, 1850, "meeting", None),
      unit(3050, 3350, "thanks", None),
    ];
    let scored_turns: Vec<ScoredTurn> = turns.into_iter().map(ScoredTurn::from).collect();
    assert!(detect_passages(&units, &scored_turns, 3800, &cfg).is_empty());

    // Low-confidence crowd chatter is still flagged when explicit confidence is provided.
    let noisy = [scored(0, 0, 1000, Some(0.92)), scored(4, 1500, 1900, Some(0.32))];
    let noisy_units = [unit(50, 450, "Hello", Some(0.95)), unit(1550, 1850, "huh", Some(0.9))];
    let got = detect_passages(&noisy_units, &noisy, 2000, &cfg);
    assert_eq!(
      got,
      [RetryInterval {
        start_ms: 1250,
        end_ms: 2000,
        reasons: UncertaintyReasons::LOW_CONFIDENCE,
        speakers: vec![4],
      }]
    );
  }

  #[test]
  fn short_replies_are_preserved_when_clean_and_flagged_when_dropped_or_overlapped() {
    let cfg = UncertaintyConfig::default();
    let turns = [
      turn(0, 0, 1200),
      turn(1, 1400, 1720), // clean 320 ms reply
      turn(2, 2000, 2320), // dropped 320 ms reply (no text)
      turn(0, 2800, 3800),
      turn(1, 3100, 3420), // overlapped 320 ms reply
    ];
    let units = [
      unit(50, 400, "Are", None),
      unit(550, 950, "ready", None),
      unit(1440, 1680, "Yes", None),
      unit(2850, 3250, "Okay", None),
      unit(3450, 3750, "then", None),
    ];
    let scored_turns: Vec<ScoredTurn> = turns.into_iter().map(ScoredTurn::from).collect();
    let got = detect_passages(&units, &scored_turns, 4000, &cfg);
    assert_eq!(
      got,
      [
        RetryInterval {
          start_ms: 1750,
          end_ms: 2570,
          reasons: UncertaintyReasons::SPEECH_GAP,
          speakers: vec![2],
        },
        RetryInterval {
          start_ms: 2850,
          end_ms: 3670,
          reasons: UncertaintyReasons::OVERLAP,
          speakers: vec![0, 1],
        },
      ]
    );
  }

  #[test]
  fn missing_confidence_is_neutral_and_never_triggers_low_confidence() {
    let cfg = UncertaintyConfig::default();
    let clean_turns = [scored(0, 0, 900, None), scored(1, 1000, 1900, None)];
    let clean_units = [unit(0, 300, "Hello", None), unit(1000, 1300, "world", None)];
    assert!(detect_passages(&clean_units, &clean_turns, 2000, &cfg).is_empty());

    // High confidence does not hide a genuine overlap.
    let overlap_turns = [scored(0, 0, 1000, Some(0.99)), scored(1, 300, 900, Some(0.99))];
    let overlap_units = [unit(100, 500, "stop", Some(0.99))];
    let got = detect_passages(&overlap_units, &overlap_turns, 1000, &cfg);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].reasons, UncertaintyReasons::OVERLAP);

    // Explicit NaN or below-threshold score flags LOW_CONFIDENCE; None next to it stays neutral.
    let mixed = [scored(0, 0, 600, Some(0.59)), scored(1, 1200, 1800, None)];
    let mixed_units = [
      unit(100, 300, "Hi", None),
      unit(1300, 1500, "bye", None),
      unit(1550, 1750, "ok", Some(f32::NAN)),
    ];
    let got = detect_passages(&mixed_units, &mixed, 2000, &cfg);
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].reasons, UncertaintyReasons::LOW_CONFIDENCE);
    assert_eq!(got[0].speakers, [0]);
    assert_eq!(got[1].reasons, UncertaintyReasons::LOW_CONFIDENCE);
    assert_eq!(got[1].speakers, [1]);
  }

  #[test]
  fn weak_or_absent_timing_and_token_anomalies_are_flagged() {
    let cfg = UncertaintyConfig::default();

    // Segment-tied / untimed tokens (Whisper/Moonshine).
    let tied = transcript(&[(" A", 0), (" b", 0), (" c.", 0)]);
    let turns = [turn(0, 0, 1000)];
    let got = detect_from_transcript(&tied, &turns, 1000, &cfg);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].reasons, UncertaintyReasons::WEAK_TIMING);
    assert_eq!(got[0].speakers, [0]);

    // Inverted, zero-duration, out-of-bounds, and implausibly sparse units/turns.
    let turns = [
      scored(0, 500, 500, None),   // zero-duration
      scored(1, 1600, 1200, None), // inverted
      scored(2, 2000, 8000, None), // sparse unit + overshoot past audio_ms
    ];
    let units = [
      unit(2100, 7500, "no", None), // 5400 ms for 2 chars (> 3000 and > 1000)
      unit(3000, 2900, "x", None),  // inverted unit
    ];
    let got = detect_passages(&units, &turns, 7600, &cfg);
    assert!(!got.is_empty());
    for interval in &got {
      assert!(interval.reasons.contains(UncertaintyReasons::WEAK_TIMING));
      assert!(interval.end_ms <= 7600);
      assert!(interval.duration_ms() > 0);
    }

    // Non-monotonic token timestamps hidden inside a word still flag localized weak timing.
    let non_mono = transcript(&[("▁Hel", 1000), ("lo", 400), ("▁ok", 1400)]);
    let turns = [turn(0, 0, 2000)];
    let got = detect_from_transcript(&non_mono, &turns, 2000, &cfg);
    assert!(!got.is_empty());
    assert!(got.iter().all(|i| i.reasons.contains(UncertaintyReasons::WEAK_TIMING)));

    // Native MOSS utterances with clean timing are not falsely flagged.
    let moss = Transcript {
      utterances: vec![Utterance {
        speaker: Some(0),
        start_ms: 0,
        end_ms: 1200,
        text: "Good morning".into(),
        tokens: 0..0,
      }],
      ..Default::default()
    };
    assert!(detect_from_transcript(&moss, &[turn(0, 0, 1200)], 1200, &cfg).is_empty());

    // Empty audio always returns no intervals.
    assert!(detect_from_transcript(&tied, &turns, 0, &cfg).is_empty());
  }

  #[test]
  fn speech_gaps_cover_internal_and_unaligned_activity_with_quantization_tolerance() {
    let cfg = UncertaintyConfig::default();

    // Small 40 ms quantization shift on a standalone turn is tolerated; 500 ms unaligned word
    // flags.
    let shifted_turns = [scored(0, 0, 300, None)];
    let shifted_units = [unit(340, 540, "Yes", None)];
    assert!(detect_passages(&shifted_units, &shifted_turns, 600, &cfg).is_empty());

    let unaligned_units = [unit(900, 1200, "ghost", None)];
    let got = detect_passages(&unaligned_units, &shifted_turns, 1500, &cfg);
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].reasons, UncertaintyReasons::SPEECH_GAP);
    assert_eq!(got[0].speakers, [0]);
    assert_eq!(got[1].reasons, UncertaintyReasons::SPEECH_GAP);
    assert!(got[1].speakers.is_empty());

    // Internal gap inside a single speaker turn with missing words.
    let long_turn = [scored(0, 0, 4000, None)];
    let sparse_words = [unit(0, 200, "Start", None), unit(3200, 3500, "end", None)];
    let got = detect_passages(&sparse_words, &long_turn, 4000, &cfg);
    assert_eq!(
      got,
      [RetryInterval {
        start_ms: 0,
        end_ms: 3450,
        reasons: UncertaintyReasons::SPEECH_GAP,
        speakers: vec![0],
      }]
    );
  }

  #[test]
  fn padding_clamping_coalescing_and_bounded_splitting_on_long_recordings() {
    let cfg = UncertaintyConfig { pad_ms: 250, max_interval_ms: 15_000, ..Default::default() };
    let two_hours_ms = 2 * 60 * 60 * 1000;
    let base = two_hours_ms + 30_000;

    // 32 s overlap plus a distinct late speech gap, preserving original 2h+ timestamps.
    let turns = [
      scored(0, base, base + 32_000, None),
      scored(1, base, base + 10_000, None),
      scored(2, base + 10_000, base + 32_000, None),
      scored(3, base + 40_000, base + 44_000, None),
    ];
    let units = [
      unit(base + 500, base + 1_000, "One", None),
      unit(base + 30_000, base + 31_000, "two", None),
    ];
    let audio_ms = base + 44_100;
    let got = detect_passages(&units, &turns, audio_ms, &cfg);
    // 32_500 ms padded overlap/gap splits into 3 balanced chunks <= 15_000 ms; tail clamps to
    // audio_ms.
    assert_eq!(got.len(), 4);
    let mut prev_end = got[0].start_ms;
    assert_eq!(prev_end, base - 250);
    for (idx, chunk) in got.iter().enumerate() {
      assert!(chunk.duration_ms() <= cfg.max_interval_ms);
      assert!(chunk.duration_ms() > 0);
      assert!(chunk.end_ms <= audio_ms);
      if idx < 3 {
        assert_eq!(chunk.start_ms, prev_end);
        prev_end = chunk.end_ms;
      }
    }
    assert_eq!(prev_end, base + 32_250);
    // First chunk sees speaker 1 overlap; last chunk of the split omits speaker 1.
    assert!(got[0].speakers.contains(&1));
    assert!(!got[2].speakers.contains(&1));
    assert!(got[2].reasons.contains(UncertaintyReasons::OVERLAP));
    assert!(got[2].reasons.contains(UncertaintyReasons::SPEECH_GAP));
    assert_eq!(got[3].start_ms, base + 39_750);
    assert_eq!(got[3].end_ms, audio_ms);
    assert_eq!(got[3].reasons, UncertaintyReasons::SPEECH_GAP);
    assert_eq!(got[3].speakers, [3]);

    // Near u32::MAX timestamps must not overflow during padding, coalescing, or splitting.
    let near_max = u32::MAX - 500;
    let extreme_turns = [scored(0, near_max, u32::MAX, None), scored(1, near_max, u32::MAX, None)];
    let extreme = detect_passages(
      &[],
      &extreme_turns,
      u32::MAX,
      &UncertaintyConfig { max_interval_ms: 200, pad_ms: 1_000, ..Default::default() },
    );
    assert_eq!(extreme.first().unwrap().start_ms, near_max - 1_000);
    assert_eq!(extreme.last().unwrap().end_ms, u32::MAX);
    assert!(extreme.iter().all(|c| c.duration_ms() <= 200));
    let total: u32 = extreme.iter().map(RetryInterval::duration_ms).sum();
    assert_eq!(total, 1_500);
  }

  #[test]
  fn more_than_eight_distinct_voices_across_scenes_including_sparse_ids() {
    let cfg = UncertaintyConfig::default();
    let mut turns = Vec::new();
    let mut units = Vec::new();
    // 14 distinct speakers across scenes, including a high sparse ID to prove no max_id + 1
    // allocation.
    let ids: [u32; 14] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, u32::MAX - 3];
    for (idx, &speaker) in ids.iter().enumerate() {
      let start = idx as u32 * 1_000;
      turns.push(scored(speaker, start, start + 800, None));
      units.push(unit(start + 100, start + 400, "hello", None));
    }
    // Overlap speakers 8, 12, and u32::MAX - 3 simultaneously in the final scene.
    let scene_start = 15_000;
    for &speaker in &[8, 12, u32::MAX - 3] {
      turns.push(scored(speaker, scene_start, scene_start + 600, None));
    }
    units.push(unit(scene_start + 100, scene_start + 450, "together", None));

    let got = detect_passages(&units, &turns, 16_000, &cfg);
    assert_eq!(
      got,
      [RetryInterval {
        start_ms: scene_start - 250,
        end_ms: scene_start + 600 + 250,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![8, 12, u32::MAX - 3],
      }]
    );
    assert_eq!(got[0].reasons.bits(), UncertaintyReasons::OVERLAP.bits());
  }

  fn fill_prob_span(
    probs: &mut [f32],
    speakers: usize,
    start: usize,
    end: usize,
    s: usize,
    p: f32,
  ) {
    for frame in start..end {
      probs[frame * speakers + s] = p;
    }
  }

  #[test]
  fn soft_prob_overlap_catches_sub_half_overlap_missed_at_half() {
    let speakers = 2;
    let frames = 100; // 1000 ms at 10 ms/frame
    let mut probs = vec![0.0f32; frames * speakers];
    fill_prob_span(&mut probs, speakers, 0, 100, 0, 0.90);
    fill_prob_span(&mut probs, speakers, 30, 50, 1, 0.35);

    let soft_cfg = UncertaintyConfig::default();
    let hard_cfg = UncertaintyConfig { overlap_prob_threshold: 0.50, ..Default::default() };

    let soft = detect_overlap_from_probs(&probs, speakers, 1000, 10, &soft_cfg).unwrap();
    assert_eq!(
      soft,
      [RetryInterval {
        start_ms: 50,
        end_ms: 750,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1],
      }]
    );

    let hard = detect_overlap_from_probs(&probs, speakers, 1000, 10, &hard_cfg).unwrap();
    assert!(hard.is_empty());
  }

  #[test]
  fn soft_prob_overlap_ignores_brief_spikes_and_alternating_turns() {
    let speakers = 2;
    let frames = 100;
    let mut probs = vec![0.0f32; frames * speakers];
    // Touching alternating speech: speaker 0 on 0..30, speaker 1 on 30..60.
    fill_prob_span(&mut probs, speakers, 0, 30, 0, 0.95);
    fill_prob_span(&mut probs, speakers, 30, 60, 1, 0.95);
    // Brief 60 ms spike (< 100 ms min_overlap_ms) on 70..76.
    fill_prob_span(&mut probs, speakers, 65, 95, 0, 0.90);
    fill_prob_span(&mut probs, speakers, 70, 76, 1, 0.42);

    let cfg = UncertaintyConfig::default();
    assert!(detect_overlap_from_probs(&probs, speakers, 1000, 10, &cfg).unwrap().is_empty());

    let spans = active_spans_from_probs(&probs, speakers, 10, cfg.overlap_prob_threshold).unwrap();
    assert_eq!(
      spans,
      [
        ActiveSpan { start_ms: 0, end_ms: 300, speakers: vec![0] },
        ActiveSpan { start_ms: 300, end_ms: 600, speakers: vec![1] },
        ActiveSpan { start_ms: 650, end_ms: 700, speakers: vec![0] },
        ActiveSpan { start_ms: 700, end_ms: 760, speakers: vec![0, 1] },
        ActiveSpan { start_ms: 760, end_ms: 950, speakers: vec![0] },
      ]
    );
  }

  #[test]
  fn soft_prob_overlap_preserves_three_way_and_reuses_splitting() {
    let speakers = 3;
    let frames = 80; // 800 ms at 10 ms/frame
    let mut probs = vec![0.0f32; frames * speakers];
    fill_prob_span(&mut probs, speakers, 0, 80, 0, 0.85);
    fill_prob_span(&mut probs, speakers, 20, 60, 1, 0.34);
    fill_prob_span(&mut probs, speakers, 30, 50, 2, 0.31);

    let cfg = UncertaintyConfig { pad_ms: 100, max_interval_ms: 300, ..Default::default() };
    let got = detect_overlap_from_probs(&probs, speakers, 800, 10, &cfg).unwrap();
    assert_eq!(
      got,
      [
        RetryInterval {
          start_ms: 100,
          end_ms: 400,
          reasons: UncertaintyReasons::OVERLAP,
          speakers: vec![0, 1, 2],
        },
        RetryInterval {
          start_ms: 400,
          end_ms: 700,
          reasons: UncertaintyReasons::OVERLAP,
          speakers: vec![0, 1, 2],
        },
      ]
    );

    // Clipping past audio_ms clamps cleanly and empty audio_ms returns empty after validation.
    let clipped = detect_overlap_from_probs(
      &probs,
      speakers,
      450,
      10,
      &UncertaintyConfig { pad_ms: 0, max_interval_ms: 1000, ..Default::default() },
    )
    .unwrap();
    assert_eq!(
      clipped,
      [RetryInterval {
        start_ms: 200,
        end_ms: 450,
        reasons: UncertaintyReasons::OVERLAP,
        speakers: vec![0, 1, 2],
      }]
    );
    assert!(detect_overlap_from_probs(&probs, speakers, 0, 10, &cfg).unwrap().is_empty());
  }

  #[test]
  fn soft_prob_overlap_ignores_non_finite_frames_and_rejects_invalid_inputs() {
    let probs = [0.90, f32::NAN, 0.85, f32::INFINITY, f32::NEG_INFINITY, 0.80, 0.90, 0.35];
    let spans = active_spans_from_probs(&probs, 2, 10, 0.30).unwrap();
    assert_eq!(
      spans,
      [
        ActiveSpan { start_ms: 0, end_ms: 20, speakers: vec![0] },
        ActiveSpan { start_ms: 20, end_ms: 30, speakers: vec![1] },
        ActiveSpan { start_ms: 30, end_ms: 40, speakers: vec![0, 1] },
      ]
    );

    let cfg = UncertaintyConfig::default();
    assert!(active_spans_from_probs(&[], 2, 10, 0.30).unwrap().is_empty());
    assert!(active_spans_from_probs(&probs, 0, 10, 0.30).is_err());
    assert!(active_spans_from_probs(&probs, 2, 0, 0.30).is_err());
    assert!(active_spans_from_probs(&[0.5, 0.6, 0.7], 2, 10, 0.30).is_err());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 0.0, 1.0, 1.5] {
      assert!(active_spans_from_probs(&probs, 2, 10, bad).is_err());
      let bad_cfg = UncertaintyConfig { overlap_prob_threshold: bad, ..cfg.clone() };
      assert!(detect_overlap_from_probs(&probs, 2, 0, 10, &bad_cfg).is_err());
    }
  }
}
