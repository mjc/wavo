// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Select bounded overlap windows from the diarizer's frame probabilities.

use super::activity::ActiveSpan;
use crate::error::{Result, bail};

#[derive(Debug, Clone)]
pub(crate) struct OverlapConfig {
  min_overlap_ms: u32,
  overlap_prob_threshold: f32,
  pad_ms: u32,
  max_interval_ms: u32,
}

impl Default for OverlapConfig {
  fn default() -> Self {
    Self { min_overlap_ms: 100, overlap_prob_threshold: 0.30, pad_ms: 250, max_interval_ms: 15_000 }
  }
}

/// Converts row-major soft diarizer frame probabilities `[frames * speakers]` into disjoint
/// half-open active spans. Non-finite probability entries are ignored (treated as inactive).
///
/// Fails if `speakers == 0`, `frame_ms == 0`, `probs.len()` is not divisible by `speakers`, or
/// `threshold` is not finite and strictly inside `(0.0, 1.0)`.
fn active_spans_from_probs(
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

/// Keep continuous overlap even if the participating speakers change mid-sentence.
/// Apply the duration threshold before padding so brief spikes stay excluded.
pub(crate) fn detect_overlap_from_probs(
  probs: &[f32],
  speakers: usize,
  audio_ms: u32,
  frame_ms: u32,
  cfg: &OverlapConfig,
) -> Result<Vec<ActiveSpan>> {
  let mut spans = active_spans_from_probs(probs, speakers, frame_ms, cfg.overlap_prob_threshold)?;
  spans.retain_mut(|s| {
    s.end_ms = s.end_ms.min(audio_ms);
    s.speakers.len() >= 2 && s.start_ms < s.end_ms
  });
  let runs = spans
    .chunk_by(|a, b| a.end_ms == b.start_ms)
    .filter(|run| run.last().unwrap().end_ms - run[0].start_ms >= cfg.min_overlap_ms);
  Ok(finalize_intervals(runs.flatten(), audio_ms, cfg))
}

fn frame_to_ms(frame_idx: usize, frame_ms: u32) -> u32 {
  (frame_idx as u64).saturating_mul(u64::from(frame_ms)).min(u64::from(u32::MAX)) as u32
}

// Padding keeps both endpoints ordered because the original spans are disjoint.
// Each balanced window includes only the slots whose padded spans intersect it.
fn finalize_intervals<'a>(
  spans: impl IntoIterator<Item = &'a ActiveSpan>,
  audio_ms: u32,
  config: &OverlapConfig,
) -> Vec<ActiveSpan> {
  let padded: Vec<_> = spans
    .into_iter()
    .map(|s| {
      (
        s.start_ms.saturating_sub(config.pad_ms),
        s.end_ms.saturating_add(config.pad_ms).min(audio_ms),
        s.speakers.as_slice(),
      )
    })
    .collect();
  let mut out = Vec::new();
  for group in padded.chunk_by(|a, b| a.1 >= b.0) {
    let mut start = group[0].0;
    let duration = group.last().unwrap().1 - start;
    let chunks = duration.div_ceil(config.max_interval_ms.max(1));
    for i in 0..chunks {
      let end = start + duration / chunks + u32::from(i < duration % chunks);
      let first = group.partition_point(|&(_, hi, _)| hi <= start);
      let last = group.partition_point(|&(lo, _, _)| lo < end);
      let mut speakers: Vec<_> =
        group[first..last].iter().flat_map(|&(_, _, ids)| ids.iter().copied()).collect();
      speakers.sort_unstable();
      speakers.dedup();
      out.push(ActiveSpan { start_ms: start, end_ms: end, speakers });
      start = end;
    }
  }
  out
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn changing_speakers_contribute_to_the_same_continuous_overlap() {
    let mut probs = vec![0.; 12 * 3];
    fill_prob_span(&mut probs, 3, 0, 12, 0, 1.);
    fill_prob_span(&mut probs, 3, 0, 6, 1, 1.);
    fill_prob_span(&mut probs, 3, 6, 12, 2, 1.);
    let got = detect_overlap_from_probs(&probs, 3, 120, 10, &OverlapConfig::default()).unwrap();
    assert_eq!(got, [ActiveSpan { start_ms: 0, end_ms: 120, speakers: vec![0, 1, 2] }]);
  }

  #[test]
  fn padded_windows_merge_and_split_without_leaking_distant_speakers() {
    let base = 7_230_000;
    let spans = [
      ActiveSpan { start_ms: base, end_ms: base + 10_000, speakers: vec![0, 1] },
      ActiveSpan { start_ms: base + 10_400, end_ms: base + 32_000, speakers: vec![0, 2] },
    ];
    let windows = finalize_intervals(&spans, base + 32_100, &OverlapConfig::default());
    assert_eq!(windows.len(), 3);
    assert_eq!(windows[0].start_ms, base - 250);
    assert_eq!(windows[0].speakers, [0, 1, 2]);
    assert_eq!(windows[1].speakers, [0, 2]);
    assert_eq!(windows[2].end_ms, base + 32_100);
    assert!(windows.windows(2).all(|p| p[0].end_ms == p[1].start_ms));
    assert!(windows.iter().all(|s| (1..=15_000).contains(&s.duration_ms())));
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

    let soft_cfg = OverlapConfig::default();
    let hard_cfg = OverlapConfig { overlap_prob_threshold: 0.50, ..Default::default() };

    let soft = detect_overlap_from_probs(&probs, speakers, 1000, 10, &soft_cfg).unwrap();
    assert_eq!(soft, [ActiveSpan { start_ms: 50, end_ms: 750, speakers: vec![0, 1] }]);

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

    let cfg = OverlapConfig::default();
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

    let cfg = OverlapConfig { pad_ms: 100, max_interval_ms: 300, ..Default::default() };
    let got = detect_overlap_from_probs(&probs, speakers, 800, 10, &cfg).unwrap();
    assert_eq!(
      got,
      [
        ActiveSpan { start_ms: 100, end_ms: 400, speakers: vec![0, 1, 2] },
        ActiveSpan { start_ms: 400, end_ms: 700, speakers: vec![0, 1, 2] },
      ]
    );

    // Clipping past audio_ms clamps cleanly and empty audio_ms returns empty after validation.
    let clipped = detect_overlap_from_probs(
      &probs,
      speakers,
      450,
      10,
      &OverlapConfig { pad_ms: 0, max_interval_ms: 1000, ..Default::default() },
    )
    .unwrap();
    assert_eq!(clipped, [ActiveSpan { start_ms: 200, end_ms: 450, speakers: vec![0, 1, 2] }]);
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

    let cfg = OverlapConfig::default();
    assert!(active_spans_from_probs(&[], 2, 10, 0.30).unwrap().is_empty());
    assert!(active_spans_from_probs(&probs, 0, 10, 0.30).is_err());
    assert!(active_spans_from_probs(&probs, 2, 0, 0.30).is_err());
    assert!(active_spans_from_probs(&[0.5, 0.6, 0.7], 2, 10, 0.30).is_err());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 0.0, 1.0, 1.5] {
      assert!(active_spans_from_probs(&probs, 2, 10, bad).is_err());
      let bad_cfg = OverlapConfig { overlap_prob_threshold: bad, ..cfg.clone() };
      assert!(detect_overlap_from_probs(&probs, 2, 0, 10, &bad_cfg).is_err());
    }
  }
}
