// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Internal additive-only candidate merge and cross-speaker leakage/duplicate suppression.
//! Primary transcript words are never mutated, deleted, or overwritten.

use std::cmp::Reverse;

/// Word from the immutable primary transcript pass, in recording milliseconds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PrimaryWord {
  pub(crate) speaker: Option<u32>,
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  pub(crate) text: String,
}

/// Candidate word with timestamps local to its retry interval (`interval_start_ms`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CandidateWord {
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  pub(crate) text: String,
  pub(crate) confidence: Option<f32>,
}

/// Candidate utterance emitted by a secondary retry pass on one retry interval.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CandidateUtterance {
  pub(crate) speaker: u32,
  /// Recording offset (ms) added to every local word timestamp in `words`.
  pub(crate) interval_start_ms: u32,
  /// Optional exclusive end bound (ms) for this retry interval in recording time.
  pub(crate) interval_end_ms: Option<u32>,
  /// Optional utterance confidence in `[0.0, 1.0]`. `None` is neutral.
  pub(crate) confidence: Option<f32>,
  /// Optional diarizer activity/energy score used to rank stronger speakers during leak checks.
  pub(crate) activity_score: Option<f32>,
  pub(crate) words: Vec<CandidateWord>,
}

/// Thresholds controlling duplicate suppression, leakage suppression, and bounds checks.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MergeConfig {
  /// Time tolerance (ms) for matching candidate words against primary words and cross-speaker
  /// leaks.
  pub(crate) dedup_window_ms: u32,
  /// Time tolerance (ms) for deduplicating identical words from the same speaker across
  /// overlapping retry intervals.
  pub(crate) boundary_tolerance_ms: u32,
  /// Minimum contiguous normalized n-gram length suppressed as cross-speaker leakage when
  /// overlapping an already-accepted stronger utterance (`0` disables n-gram suppression).
  pub(crate) leak_ngram_len: usize,
  /// Time tolerance (ms) for suppressing single leaked words duplicated by a weaker speaker
  /// inside the same retry interval as a stronger accepted speaker (`None` disables unigram
  /// suppression).
  pub(crate) unigram_leak_window_ms: Option<u32>,
  /// Minimum fraction of non-boundary-duplicate valid candidate words that must survive
  /// duplicate/leak suppression for an utterance to be emitted.
  pub(crate) min_unique_word_ratio: f32,
  /// Confidence floor for `Some(confidence)` on utterances or words; non-finite scores fail.
  pub(crate) min_confidence: f32,
  /// Optional recording length bound (ms). Words ending past this bound drop as `out_of_bounds`.
  pub(crate) audio_ms: Option<u32>,
}

impl Default for MergeConfig {
  fn default() -> Self {
    Self {
      dedup_window_ms: 600,
      boundary_tolerance_ms: 150,
      leak_ngram_len: 2,
      unigram_leak_window_ms: Some(250),
      min_unique_word_ratio: 0.5,
      min_confidence: 0.5,
      audio_ms: None,
    }
  }
}

/// Reasons a candidate word was dropped during additive merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DropReason {
  DuplicateOfPrimary,
  CrossSpeakerLeak,
  WeakEvidence,
  OutOfBounds,
}

/// Dropped candidate word counts grouped by suppression reason.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DropCounts {
  pub(crate) duplicate_of_primary: usize,
  pub(crate) cross_speaker_leak: usize,
  pub(crate) weak_evidence: usize,
  pub(crate) out_of_bounds: usize,
}

impl DropCounts {
  fn record(&mut self, reason: DropReason, count: usize) {
    match reason {
      DropReason::DuplicateOfPrimary => self.duplicate_of_primary += count,
      DropReason::CrossSpeakerLeak => self.cross_speaker_leak += count,
      DropReason::WeakEvidence => self.weak_evidence += count,
      DropReason::OutOfBounds => self.out_of_bounds += count,
    }
  }

  #[cfg(test)]
  pub(crate) const fn total(&self) -> usize {
    self.duplicate_of_primary + self.cross_speaker_leak + self.weak_evidence + self.out_of_bounds
  }
}

/// Candidate word remapped to recording milliseconds.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MappedWord {
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  pub(crate) text: String,
  pub(crate) confidence: Option<f32>,
}

/// Additive span accepted into the merge alongside the untouched primary transcript.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MergedAddition {
  pub(crate) speaker: u32,
  pub(crate) start_ms: u32,
  pub(crate) end_ms: u32,
  pub(crate) text: String,
  pub(crate) words: Vec<MappedWord>,
  pub(crate) confidence: Option<f32>,
  pub(crate) interval_start_ms: u32,
}

/// Output of additive-only merge: immutable `primary`, accepted `additions`, and `dropped` counts.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MergeResult {
  pub(crate) primary: Vec<PrimaryWord>,
  pub(crate) additions: Vec<MergedAddition>,
  pub(crate) dropped: DropCounts,
}

struct NormalizedPrimary {
  start_ms: u32,
  end_ms: u32,
  norm: String,
}

struct PreparedWord {
  start_ms: u32,
  end_ms: u32,
  text: String,
  norm: String,
  confidence: Option<f32>,
  drop: Option<DropReason>,
  boundary_dup: bool,
}

struct PreparedUtterance {
  orig_idx: usize,
  speaker: u32,
  interval_start_ms: u32,
  interval_end_ms: Option<u32>,
  start_ms: u32,
  end_ms: u32,
  confidence: Option<f32>,
  activity_score: Option<f32>,
  words: Vec<PreparedWord>,
  non_primary_dup_count: usize,
}

struct AcceptedWord {
  start_ms: u32,
  end_ms: u32,
  norm: String,
}

struct AcceptedUtterance {
  speaker: u32,
  interval_start_ms: u32,
  interval_end_ms: Option<u32>,
  start_ms: u32,
  end_ms: u32,
  words: Vec<AcceptedWord>,
}

/// Merges retry `candidates` additively onto `primary` without mutating, deleting, or overwriting
/// any primary word.
pub(crate) fn merge_candidates(
  primary: &[PrimaryWord],
  candidates: &[CandidateUtterance],
  cfg: &MergeConfig,
) -> MergeResult {
  let primary_copy = primary.to_vec();
  let mut dropped = DropCounts::default();
  if candidates.is_empty() {
    return MergeResult { primary: primary_copy, additions: Vec::new(), dropped };
  }

  let norm_primary: Vec<NormalizedPrimary> = primary
    .iter()
    .filter_map(|w| {
      let norm = normalize_word(&w.text);
      (!norm.is_empty() && w.end_ms > w.start_ms).then_some(NormalizedPrimary {
        start_ms: w.start_ms,
        end_ms: w.end_ms,
        norm,
      })
    })
    .collect();

  let mut prepared = Vec::with_capacity(candidates.len());
  for (orig_idx, utt) in candidates.iter().enumerate() {
    if let Some(p) = prepare_utterance(orig_idx, utt, &norm_primary, cfg, &mut dropped) {
      prepared.push(p);
    }
  }

  prepared.sort_by(compare_strength_desc);

  let mut accepted: Vec<AcceptedUtterance> = Vec::new();
  let mut additions: Vec<MergedAddition> = Vec::new();

  for mut utt in prepared {
    let total_valid = utt.words.len();

    // 1. Suppress cross-speaker repeated n-grams overlapping stronger accepted utterances.
    suppress_cross_speaker_leaks(&mut utt, &accepted, cfg);

    // 2. Deduplicate same-speaker boundary words emitted by overlapping retry intervals.
    let utt_speaker = utt.speaker;
    let utt_interval = (utt.interval_start_ms, utt.interval_end_ms.unwrap_or(utt.end_ms));
    let mut boundary_dups = 0usize;
    for w in &mut utt.words {
      if w.drop.is_some() {
        continue;
      }
      if is_same_speaker_boundary_dup(
        w,
        utt_speaker,
        utt_interval,
        &accepted,
        cfg.boundary_tolerance_ms,
      ) {
        w.drop = Some(DropReason::DuplicateOfPrimary);
        w.boundary_dup = true;
        boundary_dups += 1;
      }
    }

    // 3. Drop low-ratio remnants as weak evidence (excluding same-speaker boundary continuations).
    let surviving = utt.words.iter().filter(|w| w.drop.is_none()).count();
    let ratio_denom = total_valid.saturating_sub(boundary_dups);
    let min_ratio = if cfg.min_unique_word_ratio.is_finite() {
      cfg.min_unique_word_ratio.clamp(0.0, 1.0)
    } else {
      0.0
    };
    let weak_ratio =
      surviving > 0 && ratio_denom > 0 && (surviving as f32) / (ratio_denom as f32) < min_ratio;
    if weak_ratio {
      for w in &mut utt.words {
        if w.drop.is_none() {
          w.drop = Some(DropReason::WeakEvidence);
        }
      }
    }

    // 4. Record drop counts and emit contiguous surviving runs.
    let mut accepted_words = Vec::new();
    let mut run: Vec<MappedWord> = Vec::new();
    for w in utt.words {
      if let Some(reason) = w.drop {
        dropped.record(reason, 1);
        flush_run(&mut run, &utt.speaker, utt.confidence, utt.interval_start_ms, &mut additions);
        continue;
      }
      accepted_words.push(AcceptedWord { start_ms: w.start_ms, end_ms: w.end_ms, norm: w.norm });
      run.push(MappedWord {
        start_ms: w.start_ms,
        end_ms: w.end_ms,
        text: w.text,
        confidence: w.confidence,
      });
    }
    flush_run(&mut run, &utt.speaker, utt.confidence, utt.interval_start_ms, &mut additions);

    if !accepted_words.is_empty() {
      let start_ms = accepted_words.first().map_or(utt.start_ms, |w| w.start_ms);
      let end_ms = accepted_words.last().map_or(utt.end_ms, |w| w.end_ms);
      accepted.push(AcceptedUtterance {
        speaker: utt.speaker,
        interval_start_ms: utt.interval_start_ms,
        interval_end_ms: utt.interval_end_ms,
        start_ms,
        end_ms,
        words: accepted_words,
      });
    }
  }

  additions.sort_by_key(|a| (a.start_ms, a.end_ms, a.speaker, a.interval_start_ms));
  MergeResult { primary: primary_copy, additions, dropped }
}

fn prepare_utterance(
  orig_idx: usize,
  utt: &CandidateUtterance,
  norm_primary: &[NormalizedPrimary],
  cfg: &MergeConfig,
  dropped: &mut DropCounts,
) -> Option<PreparedUtterance> {
  if utt.words.is_empty() {
    return None;
  }

  if let Some(end) = utt.interval_end_ms
    && end <= utt.interval_start_ms
  {
    dropped.record(DropReason::OutOfBounds, utt.words.len());
    return None;
  }

  if is_weak_confidence(utt.confidence, cfg.min_confidence) {
    dropped.record(DropReason::WeakEvidence, utt.words.len());
    return None;
  }

  let mut words = Vec::with_capacity(utt.words.len());
  let mut non_primary_dup_count = 0usize;
  let mut min_start = u32::MAX;
  let mut max_end = 0u32;

  for cw in &utt.words {
    let Some((start_ms, end_ms)) = map_and_validate_word_span(cw, utt, cfg.audio_ms) else {
      dropped.record(DropReason::OutOfBounds, 1);
      continue;
    };

    if is_weak_confidence(cw.confidence, cfg.min_confidence) {
      dropped.record(DropReason::WeakEvidence, 1);
      continue;
    }

    let norm = normalize_word(&cw.text);
    if norm.is_empty() {
      dropped.record(DropReason::WeakEvidence, 1);
      continue;
    }

    let dup_primary = norm_primary.iter().any(|p| {
      p.norm == norm && spans_within(start_ms, end_ms, p.start_ms, p.end_ms, cfg.dedup_window_ms)
    });
    if !dup_primary {
      non_primary_dup_count += 1;
    }
    min_start = min_start.min(start_ms);
    max_end = max_end.max(end_ms);
    words.push(PreparedWord {
      start_ms,
      end_ms,
      text: cw.text.clone(),
      norm,
      confidence: cw.confidence,
      drop: dup_primary.then_some(DropReason::DuplicateOfPrimary),
      boundary_dup: false,
    });
  }

  if words.is_empty() {
    return None;
  }

  Some(PreparedUtterance {
    orig_idx,
    speaker: utt.speaker,
    interval_start_ms: utt.interval_start_ms,
    interval_end_ms: utt.interval_end_ms,
    start_ms: min_start,
    end_ms: max_end,
    confidence: utt.confidence,
    activity_score: utt.activity_score,
    words,
    non_primary_dup_count,
  })
}

fn map_and_validate_word_span(
  cw: &CandidateWord,
  utt: &CandidateUtterance,
  audio_ms: Option<u32>,
) -> Option<(u32, u32)> {
  if cw.end_ms <= cw.start_ms {
    return None;
  }
  let start_ms = utt.interval_start_ms.checked_add(cw.start_ms)?;
  let end_ms = utt.interval_start_ms.checked_add(cw.end_ms)?;
  if let Some(iend) = utt.interval_end_ms
    && end_ms > iend
  {
    return None;
  }
  if let Some(max_ms) = audio_ms
    && end_ms > max_ms
  {
    return None;
  }
  Some((start_ms, end_ms))
}

fn suppress_cross_speaker_leaks(
  utt: &mut PreparedUtterance,
  accepted: &[AcceptedUtterance],
  cfg: &MergeConfig,
) {
  let mut leaked = vec![false; utt.words.len()];

  if cfg.leak_ngram_len > 0 {
    mark_leaked_ngrams(utt, accepted, cfg.leak_ngram_len, cfg.dedup_window_ms, false, &mut leaked);
  }
  if let Some(window_ms) = cfg.unigram_leak_window_ms {
    mark_leaked_ngrams(utt, accepted, 1, window_ms, true, &mut leaked);
  }

  for (w, is_leak) in utt.words.iter_mut().zip(leaked) {
    if is_leak && w.drop.is_none() {
      w.drop = Some(DropReason::CrossSpeakerLeak);
    }
  }
}

fn mark_leaked_ngrams(
  utt: &PreparedUtterance,
  accepted: &[AcceptedUtterance],
  n: usize,
  window_ms: u32,
  same_interval_only: bool,
  leaked: &mut [bool],
) {
  if utt.words.len() < n {
    return;
  }

  for i in 0..=utt.words.len() - n {
    let window = &utt.words[i..i + n];
    if window.iter().any(|w| w.drop.is_some()) {
      continue;
    }
    let w_start = window[0].start_ms;
    let w_end = window[n - 1].end_ms;
    let is_leak = accepted.iter().any(|acc| {
      if acc.speaker == utt.speaker || acc.words.len() < n {
        return false;
      }
      if same_interval_only
        && (acc.interval_start_ms != utt.interval_start_ms
          || acc.interval_end_ms != utt.interval_end_ms)
      {
        return false;
      }
      if !spans_within(w_start, w_end, acc.start_ms, acc.end_ms, window_ms) {
        return false;
      }
      acc.words.windows(n).any(|aw| {
        let a_start = aw[0].start_ms;
        let a_end = aw[n - 1].end_ms;
        spans_within(w_start, w_end, a_start, a_end, window_ms)
          && window.iter().zip(aw).all(|(cw, pw)| cw.norm == pw.norm)
      })
    });
    if is_leak {
      for flag in &mut leaked[i..i + n] {
        *flag = true;
      }
    }
  }
}

fn is_same_speaker_boundary_dup(
  w: &PreparedWord,
  speaker: u32,
  utt_interval: (u32, u32),
  accepted: &[AcceptedUtterance],
  tolerance_ms: u32,
) -> bool {
  accepted.iter().any(|acc| {
    if acc.speaker != speaker {
      return false;
    }
    let acc_end = acc.interval_end_ms.unwrap_or(acc.end_ms);
    if !spans_within(utt_interval.0, utt_interval.1, acc.interval_start_ms, acc_end, tolerance_ms) {
      return false;
    }
    acc.words.iter().any(|aw| {
      aw.norm == w.norm && spans_within(w.start_ms, w.end_ms, aw.start_ms, aw.end_ms, tolerance_ms)
    })
  })
}

fn flush_run(
  run: &mut Vec<MappedWord>,
  speaker: &u32,
  confidence: Option<f32>,
  interval_start_ms: u32,
  additions: &mut Vec<MergedAddition>,
) {
  if run.is_empty() {
    return;
  }
  let words = std::mem::take(run);
  let start_ms = words[0].start_ms;
  let end_ms = words[words.len() - 1].end_ms;
  let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
  additions.push(MergedAddition {
    speaker: *speaker,
    start_ms,
    end_ms,
    text,
    words,
    confidence,
    interval_start_ms,
  });
}

fn compare_strength_desc(a: &PreparedUtterance, b: &PreparedUtterance) -> std::cmp::Ordering {
  let finite_or_min = |v: Option<f32>| v.filter(|x| x.is_finite()).unwrap_or(f32::NEG_INFINITY);
  finite_or_min(b.activity_score)
    .total_cmp(&finite_or_min(a.activity_score))
    .then_with(|| finite_or_min(b.confidence).total_cmp(&finite_or_min(a.confidence)))
    .then_with(|| b.non_primary_dup_count.cmp(&a.non_primary_dup_count))
    .then_with(|| Reverse(b.speaker).cmp(&Reverse(a.speaker)))
    .then_with(|| Reverse(b.start_ms).cmp(&Reverse(a.start_ms)))
    .then_with(|| Reverse(b.orig_idx).cmp(&Reverse(a.orig_idx)))
}

fn is_weak_confidence(confidence: Option<f32>, min_confidence: f32) -> bool {
  confidence.is_some_and(|score| !score.is_finite() || score < min_confidence)
}

fn spans_within(a_start: u32, a_end: u32, b_start: u32, b_end: u32, tolerance_ms: u32) -> bool {
  a_start <= b_end.saturating_add(tolerance_ms) && b_start <= a_end.saturating_add(tolerance_ms)
}

fn normalize_word(text: &str) -> String {
  text.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  fn pw(speaker: Option<u32>, start_ms: u32, end_ms: u32, text: &str) -> PrimaryWord {
    PrimaryWord { speaker, start_ms, end_ms, text: text.to_string() }
  }

  fn cw(start_ms: u32, end_ms: u32, text: &str, confidence: Option<f32>) -> CandidateWord {
    CandidateWord { start_ms, end_ms, text: text.to_string(), confidence }
  }

  fn utt(
    speaker: u32,
    interval_start_ms: u32,
    interval_end_ms: Option<u32>,
    confidence: Option<f32>,
    activity_score: Option<f32>,
    words: Vec<CandidateWord>,
  ) -> CandidateUtterance {
    CandidateUtterance {
      speaker,
      interval_start_ms,
      interval_end_ms,
      confidence,
      activity_score,
      words,
    }
  }

  #[test]
  fn primary_is_immutable_and_quiet_interjection_is_added() {
    let primary = vec![
      pw(Some(0), 0, 300, "We"),
      pw(Some(0), 300, 650, "should"),
      pw(Some(0), 650, 1000, "go."),
    ];
    let snapshot = primary.clone();
    let candidates = vec![utt(
      1,
      400,
      Some(1000),
      Some(0.85),
      Some(0.45),
      vec![cw(50, 220, "wait", None), cw(230, 420, "no", None)],
    )];

    let res = merge_candidates(&primary, &candidates, &MergeConfig::default());
    assert_eq!(res.primary, snapshot);
    assert_eq!(res.dropped, DropCounts::default());
    assert_eq!(res.additions.len(), 1);
    let add = &res.additions[0];
    assert_eq!(add.speaker, 1);
    assert_eq!(add.start_ms, 450);
    assert_eq!(add.end_ms, 820);
    assert_eq!(add.text, "wait no");
    assert_eq!(add.interval_start_ms, 400);
  }

  #[test]
  fn duplicate_of_primary_is_suppressed_with_punctuation_normalization() {
    let primary = vec![
      pw(Some(0), 1000, 1300, "Don't"),
      pw(Some(0), 1300, 1600, "stop!"),
      pw(Some(0), 1600, 1900, "now."),
    ];
    let candidates = vec![utt(
      1,
      900,
      Some(2100),
      Some(0.90),
      Some(0.60),
      vec![
        cw(120, 400, "dont", None),
        cw(410, 700, "stop", None),
        cw(720, 980, "NOW", None),
        cw(990, 1180, "um", None),
      ],
    )];

    let res = merge_candidates(&primary, &candidates, &MergeConfig::default());
    assert_eq!(res.primary, primary);
    // 3/4 matched primary, so remaining 1/4 ("um") drops as weak_evidence.
    assert!(res.additions.is_empty());
    assert_eq!(res.dropped.duplicate_of_primary, 3);
    assert_eq!(res.dropped.weak_evidence, 1);
    assert_eq!(res.dropped.total(), 4);
  }

  #[test]
  fn cross_speaker_two_gram_leakage_is_suppressed_keeping_stronger_speaker() {
    let candidates = vec![
      // Weaker speaker listed first to verify ranking is by activity_score, not input order.
      utt(
        1,
        1000,
        Some(3000),
        Some(0.85),
        Some(0.35),
        vec![
          cw(100, 350, "turn", None),
          cw(360, 620, "left,", None),
          cw(650, 900, "hold", None),
          cw(910, 1180, "on", None),
          cw(1190, 1480, "please", None),
        ],
      ),
      utt(
        0,
        1000,
        Some(3000),
        Some(0.80),
        Some(0.90),
        vec![
          cw(80, 340, "turn", None),
          cw(350, 610, "left", None),
          cw(620, 900, "right", None),
          cw(910, 1200, "now", None),
        ],
      ),
    ];

    let res = merge_candidates(&[], &candidates, &MergeConfig::default());
    assert_eq!(res.dropped.cross_speaker_leak, 2);
    assert_eq!(res.dropped.weak_evidence, 0);
    assert_eq!(res.additions.len(), 2);
    assert_eq!(res.additions[0].speaker, 0);
    assert_eq!(res.additions[0].text, "turn left right now");
    assert_eq!(res.additions[1].speaker, 1);
    assert_eq!(res.additions[1].text, "hold on please");
  }

  #[test]
  fn identical_words_and_phrases_by_different_speakers_at_distinct_times_are_preserved() {
    let candidates = vec![
      utt(
        0,
        0,
        Some(1000),
        Some(0.9),
        Some(0.8),
        vec![cw(100, 350, "Thank", None), cw(360, 620, "you.", None)],
      ),
      utt(
        1,
        2000,
        Some(3000),
        Some(0.9),
        Some(0.75),
        vec![cw(100, 350, "Thank", None), cw(360, 620, "you!", None)],
      ),
      utt(2, 4000, Some(4500), Some(0.9), Some(0.7), vec![cw(50, 250, "Yes", None)]),
      utt(3, 5200, Some(5700), Some(0.9), Some(0.7), vec![cw(50, 250, "Yes", None)]),
    ];

    let res = merge_candidates(&[], &candidates, &MergeConfig::default());
    assert_eq!(res.dropped.total(), 0);
    let texts: Vec<_> = res.additions.iter().map(|a| (a.speaker, a.text.as_str())).collect();
    assert_eq!(texts, [(0, "Thank you."), (1, "Thank you!"), (2, "Yes"), (3, "Yes")]);
  }

  #[test]
  fn overlapping_chunk_boundary_deduplicates_same_speaker_without_dropping_continuation() {
    let candidates = vec![
      utt(
        1,
        0,
        Some(3000),
        Some(0.85),
        Some(0.8),
        vec![cw(2500, 2720, "keep", None), cw(2730, 2950, "going", None)],
      ),
      utt(
        1,
        2400,
        Some(4500),
        Some(0.85),
        Some(0.79),
        vec![cw(110, 330, "keep", None), cw(340, 560, "going", None), cw(580, 900, "faster", None)],
      ),
    ];

    let res = merge_candidates(&[], &candidates, &MergeConfig::default());
    assert_eq!(res.dropped.duplicate_of_primary, 2);
    assert_eq!(res.dropped.weak_evidence, 0);
    assert_eq!(res.additions.len(), 2);
    assert_eq!(res.additions[0].text, "keep going");
    assert_eq!(res.additions[1].text, "faster");
    assert_eq!(res.additions[1].start_ms, 2980);
  }

  #[test]
  fn weak_empty_and_out_of_bounds_candidates_leave_primary_untouched() {
    let primary = vec![pw(Some(0), 0, 500, "Hello")];
    assert_eq!(merge_candidates(&primary, &[], &MergeConfig::default()).primary, primary);

    let candidates = vec![
      // Empty words.
      utt(1, 0, Some(1000), Some(0.9), Some(0.8), vec![]),
      // Weak utterance confidence.
      utt(1, 0, Some(1000), Some(0.20), Some(0.8), vec![cw(100, 300, "ghost", None)]),
      // Non-finite utterance confidence.
      utt(1, 0, Some(1000), Some(f32::NAN), Some(0.8), vec![cw(100, 300, "nanword", None)]),
      // Inverted interval.
      utt(1, 1000, Some(900), Some(0.9), Some(0.8), vec![cw(0, 100, "badinterval", None)]),
      // Inverted local word, zero-length word, past interval_end_ms, u32 overflow, past audio_ms.
      utt(
        2,
        1000,
        Some(2000),
        Some(0.9),
        Some(0.8),
        vec![
          cw(400, 300, "inverted", None),
          cw(400, 400, "zero", None),
          cw(900, 1200, "pastinterval", None),
          cw(u32::MAX, u32::MAX, "overflow", None),
          cw(600, 900, "pastaudio", None),
          cw(100, 300, "...", None),
          cw(310, 480, "quiet", Some(0.1)),
        ],
      ),
    ];

    let cfg = MergeConfig { audio_ms: Some(1800), ..Default::default() };
    let res = merge_candidates(&primary, &candidates, &cfg);
    assert_eq!(res.primary, primary);
    assert!(res.additions.is_empty());
    assert_eq!(res.dropped.weak_evidence, 4);
    assert_eq!(res.dropped.out_of_bounds, 6);
  }

  #[test]
  fn default_dedup_window_handles_interpolated_primary_drift_and_keeps_distinct_repeats() {
    let cfg = MergeConfig::default();
    assert_eq!(cfg.dedup_window_ms, 600);

    // Primary timestamp sits 500 ms before the streaming candidate word.
    let primary = vec![pw(Some(0), 1000, 1200, "Wait"), pw(Some(0), 3000, 3200, "later")];
    let candidates = vec![
      // Drifted duplicate of "Wait" (gap 500 ms <= 600 ms): suppressed.
      utt(1, 1000, Some(2200), Some(0.9), Some(0.7), vec![cw(700, 900, "wait", None)]),
      // Distinct-time repeat of "Wait" (gap 700 ms > 600 ms): preserved.
      utt(1, 1500, Some(2500), Some(0.9), Some(0.7), vec![cw(400, 600, "wait", None)]),
    ];

    let res = merge_candidates(&primary, &candidates, &cfg);
    assert_eq!(res.dropped.duplicate_of_primary, 1);
    assert_eq!(res.dropped.weak_evidence, 0);
    assert_eq!(res.additions.len(), 1);
    assert_eq!(res.additions[0].start_ms, 1900);
    assert_eq!(res.additions[0].text, "wait");
  }

  #[test]
  fn unigram_cross_speaker_leak_suppressed_only_in_tight_same_interval_window() {
    let cfg = MergeConfig::default();
    assert_eq!(cfg.unigram_leak_window_ms, Some(250));

    let same_interval_echo = vec![
      // Stronger speaker owns "He said no".
      utt(
        0,
        1000,
        Some(3000),
        Some(0.9),
        Some(0.85),
        vec![cw(100, 260, "He", None), cw(280, 460, "said", None), cw(480, 660, "no", None)],
      ),
      // Weaker speaker echoes lone "he" 150 ms away in the same retry interval.
      utt(1, 1000, Some(3000), Some(0.85), Some(0.40), vec![cw(410, 570, "he", None)]),
      // Third speaker says "he" 400 ms after stronger speaker's "He" (outside 250 ms window).
      utt(2, 1000, Some(3000), Some(0.85), Some(0.35), vec![cw(660, 820, "he", None)]),
      // Fourth speaker overlaps in time but comes from a different retry interval.
      utt(3, 900, Some(3000), Some(0.85), Some(0.35), vec![cw(200, 360, "he", None)]),
    ];

    let res = merge_candidates(&[], &same_interval_echo, &cfg);
    assert_eq!(res.dropped.cross_speaker_leak, 1);
    assert_eq!(res.dropped.weak_evidence, 0);
    let kept: Vec<_> = res.additions.iter().map(|a| (a.speaker, a.text.as_str())).collect();
    assert_eq!(kept, [(3, "he"), (0, "He said no"), (2, "he")]);

    // Unigram suppression works independently when n-gram suppression is disabled.
    let unigram_only = MergeConfig { leak_ngram_len: 0, ..Default::default() };
    let res_uni = merge_candidates(&[], &same_interval_echo[..2], &unigram_only);
    assert_eq!(res_uni.dropped.cross_speaker_leak, 1);
    assert_eq!(res_uni.additions.len(), 1);
    assert_eq!(res_uni.additions[0].speaker, 0);

    // Disabling unigram suppression preserves the concurrent lone word.
    let disabled = MergeConfig { unigram_leak_window_ms: None, ..Default::default() };
    let res_off = merge_candidates(&[], &same_interval_echo[..2], &disabled);
    assert_eq!(res_off.dropped.cross_speaker_leak, 0);
    assert_eq!(res_off.additions.len(), 2);
  }
}
