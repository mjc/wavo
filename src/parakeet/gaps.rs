// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Retry skipped sentences in isolation and stalled repetitions with their original context.

use super::FRAME_MS;
use crate::Token;
use crate::error::Result;

fn samples(ms: u32) -> usize {
  ms as usize * 16
}

fn energy(pcm: &[f32]) -> f64 {
  pcm.iter().map(|&x| f64::from(x).powi(2)).sum()
}

// Compare with up to four seconds on either side. A change in recording level
// scales the gap and its surroundings equally. Exclude the gap from the reference.
fn sustained(pcm: &[f32], a: u32, b: u32) -> bool {
  let start = samples(a + FRAME_MS);
  let end = samples(b);
  if end > pcm.len() {
    return false;
  }
  let context = samples(4000);
  let before = &pcm[start.saturating_sub(context)..start];
  let after = &pcm[end..(end + context).min(pcm.len())];
  let reference = (energy(before) + energy(after)) / (before.len() + after.len()) as f64;
  if reference == 0.0 {
    return false;
  }
  // At least three quarters of the blocks must be within 12 dB of the
  // surrounding RMS or louder. Brief transients don't qualify a pause.
  let blocks = pcm[start..end].chunks_exact(samples(200));
  let needed = (3 * blocks.len()).div_ceil(4);
  blocks.filter(|b| energy(b) >= reference * b.len() as f64 / 16.0).count() >= needed
}

// Target -24 dBFS RMS in the gap. Limit gain against the padded crop's peak
// so both decodes see exactly the same samples in their shared interval.
fn normalize(padded: &[f32], gap: &[f32]) -> Vec<f32> {
  const TARGET_RMS: f32 = 0.063_095_73;
  let rms = (energy(gap) / gap.len() as f64).sqrt() as f32;
  let peak = padded.iter().fold(0.0_f32, |peak, x| peak.max(x.abs()));
  let gain = (TARGET_RMS / rms).min(1.0 / peak).min(f32::MAX);
  padded.iter().map(|x| x * gain).collect()
}

fn sentence_end(token: &Token) -> bool {
  token.piece.ends_with(['.', '!', '?'])
}

pub(super) enum Retry {
  Sentence,
  Repeat,
}

// Accept one repeated word, either space-separated or hyphenated. A loop at
// a single frame is not evidence for extra words, even if the text agrees.
fn repeated_run(run: &[Token]) -> bool {
  let Some(first) = run.first() else { return false };
  let Some(word) = first.piece.strip_prefix('▁') else { return false };
  if !word.chars().any(char::is_alphabetic)
    || run.windows(2).any(|p| !(FRAME_MS..=400).contains(&(p[1].start_ms - p[0].start_ms)))
  {
    return false;
  }
  if run.iter().all(|t| t.id == first.id) {
    return run.len() >= 4;
  }
  let (pairs, rest) = run[1..].as_chunks::<2>();
  rest.is_empty()
    && pairs.len() >= 3
    && pairs.iter().all(|[dash, part]| dash.piece == "-" && part.piece == word)
}

fn recover_repeat(
  pcm: &[f32],
  tokens: &mut Vec<Token>,
  mut decode: impl FnMut(&[f32], Retry) -> Result<Vec<Token>>,
) -> Result<()> {
  // The wrong predictor history can start before the blanks. Preserve context
  // on both sides, but cap the single retry even on very long recordings.
  let Some(at) = tokens.array_windows().position(|[_, first, second, next]| {
    first.id == second.id
      && first.piece.starts_with('▁')
      && !sentence_end(first)
      && next.piece.starts_with('▁')
      && (FRAME_MS..=480).contains(&(second.start_ms - first.start_ms))
      && (800..2000).contains(&(next.start_ms - second.start_ms))
      && sustained(pcm, second.start_ms, next.start_ms)
  }) else {
    return Ok(());
  };
  let left = &tokens[at];
  let right = &tokens[at + 3];
  let offset = tokens[at + 1].start_ms.saturating_sub(8000);
  let end = (samples(right.start_ms) + samples(10_000)).min(pcm.len());
  let mut retry = decode(&pcm[samples(offset)..end], Retry::Repeat)?;
  for t in &mut retry {
    t.start_ms += offset;
  }
  // Only replace the two suspect words. Both surrounding tokens must match
  // exactly, including time, and the new run must cover the missing interval.
  let Some(lo) = retry.iter().position(|t| t == left) else { return Ok(()) };
  let Some(hi) = retry.iter().position(|t| t == right) else { return Ok(()) };
  if hi > lo + 1
    && retry[lo + 1].start_ms.abs_diff(tokens[at + 1].start_ms) <= FRAME_MS
    && right.start_ms - retry[hi - 1].start_ms <= 400
    && repeated_run(&retry[lo + 1..hi])
  {
    tokens.splice(at + 1..at + 3, retry.drain(lo + 1..hi));
  }
  Ok(())
}

pub(super) fn recover(
  pcm: &[f32],
  tokens: &mut Vec<Token>,
  mut decode: impl FnMut(&[f32], Retry) -> Result<Vec<Token>>,
) -> Result<()> {
  // Prefer one missing sentence per chunk. Only insert between
  // sentences, where a retry cannot split a word or replace existing text.
  let gap = tokens
    .windows(2)
    .enumerate()
    .filter_map(|(i, pair)| {
      let (left, right) = (&pair[0], &pair[1]);
      let (a, b) = (left.start_ms, right.start_ms);
      if !(2000..=8000).contains(&(b - a)) || !sentence_end(left) || !right.piece.starts_with('▁')
      {
        return None;
      }
      sustained(pcm, a, b).then_some((i + 1, a, b))
    })
    .max_by_key(|&(_, a, b)| b - a);
  let Some((at, a, b)) = gap else { return recover_repeat(pcm, tokens, decode) };

  let (start, end) = (samples(a + FRAME_MS), samples(b));
  let left = samples(a.saturating_sub(2 * FRAME_MS));
  let right = (end + samples(2 * FRAME_MS)).min(pcm.len());
  let padded = normalize(&pcm[left..right], &pcm[start..end]);
  let mut candidate = decode(&padded[start - left..end - left], Retry::Sentence)?;
  let [first, .., last] = &candidate[..] else { return Ok(()) };
  let duration = b - a - FRAME_MS;
  if !first.piece.starts_with('▁') || !sentence_end(last) || last.start_ms >= duration {
    return Ok(());
  }
  // Require words across the gap, not a short phrase near one edge or a loop.
  let words: Vec<_> = candidate.iter().filter(|t| t.piece.starts_with('▁')).collect();
  let [_, _, _, .., last_word] = &words[..] else { return Ok(()) };
  if first.start_ms > duration / 4
    || last_word.start_ms < 3 * duration / 4
    || words.windows(3).all(|triple| triple[0].id == triple[2].id)
  {
    return Ok(());
  }

  // Require the same sentence with two frames of context on either side.
  let check = decode(&padded, Retry::Sentence)?;
  if !candidate.iter().map(|t| t.id).eq(check.iter().map(|t| t.id)) {
    return Ok(());
  }
  for token in &mut candidate {
    token.start_ms += a + FRAME_MS;
  }
  tokens.splice(at..at, candidate);
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  fn token(start_ms: u32, id: u32, piece: &str) -> Token {
    Token { start_ms, id, piece: piece.into() }
  }

  fn stalled() -> Vec<Token> {
    vec![
      token(9600, 1, "▁Say"),
      token(10_000, 2, "▁go"),
      token(10_240, 2, "▁go"),
      token(11_200, 3, "▁now"),
    ]
  }

  #[test]
  fn restores_only_the_anchored_run_with_absolute_times() {
    let mut tokens = stalled();
    let mut calls = 0;
    recover(&vec![0.1; samples(40_000)], &mut tokens, |clip, retry| {
      calls += 1;
      assert!(matches!(retry, Retry::Repeat));
      assert_eq!(clip.len(), samples(19_200));
      Ok(vec![
        token(7600, 1, "▁Say"),
        token(8000, 4, "▁run"),
        token(8080, 5, "-"),
        token(8160, 6, "run"),
        token(8320, 5, "-"),
        token(8480, 6, "run"),
        token(8640, 5, "-"),
        token(8800, 6, "run"),
        token(9200, 3, "▁now"),
        token(9600, 7, "▁extra"),
      ])
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(tokens.len(), 9);
    assert_eq!(tokens[0], stalled()[0]);
    assert_eq!(tokens[1], token(10_000, 4, "▁run"));
    assert_eq!(tokens[7], token(10_800, 6, "run"));
    assert_eq!(tokens[8], stalled()[3]);
  }

  #[test]
  fn rejects_stalled_or_unanchored_retries() {
    let pcm = vec![0.1; samples(12_000)];
    let mut original = stalled();
    for token in &mut original {
      token.start_ms -= 2000;
    }
    let mut retry = original.clone();
    retry.insert(3, token(8480, 2, "▁go"));
    retry.insert(4, token(8800, 2, "▁go"));
    for (i, bad) in [
      (0, token(7600, 4, "▁Other")),
      (1, token(8160, 2, "▁go")),
      (2, token(8000, 2, "▁go")),
      (3, token(8480, 4, "▁Other")),
      (4, token(8720, 2, "▁go")),
      (5, token(9280, 3, "▁now")),
    ] {
      let mut tokens = original.clone();
      let mut candidate = retry.clone();
      candidate[i] = bad;
      recover(&pcm, &mut tokens, |_, _| Ok(candidate.clone())).unwrap();
      assert_eq!(tokens, original);
    }
    let mut tokens = original;
    recover(&pcm, &mut tokens, |_, _| Ok(retry.clone())).unwrap();
    assert_eq!(tokens, retry);
  }

  #[test]
  fn skips_quiet_pauses_and_unrepeated_words() {
    let mut tokens = stalled();
    let mut pcm = vec![0.1; samples(12_000)];
    pcm[samples(10_320)..samples(11_200)].fill(0.);
    recover(&pcm, &mut tokens, |_, _| panic!("unexpected retry")).unwrap();
    pcm.fill(0.1);
    tokens[1] = token(10_000, 4, "▁stop");
    recover(&pcm, &mut tokens, |_, _| panic!("unexpected retry")).unwrap();
  }

  fn sentence() -> Vec<Token> {
    vec![
      token(80, 1, "▁We"),
      token(320, 2, "▁can"),
      token(640, 3, "▁go"),
      token(2720, 4, "▁now"),
      token(2960, 5, "."),
    ]
  }

  #[test]
  fn activity_tracks_local_level_and_rejects_background() {
    for level in [0.1, 0.001] {
      let mut pcm = vec![level; samples(12_000)];
      // A loud passage outside the context window must not suppress this gap.
      pcm[..samples(1000)].fill(1.);
      let gap = samples(6080)..samples(9000);
      pcm[gap.clone()].fill(level / 3.);
      assert!(sustained(&pcm, 6000, 9000));
      pcm[gap].fill(level / 5.);
      assert!(!sustained(&pcm, 6000, 9000));
    }
    assert!(!sustained(&vec![0.; samples(2400)], 0, 2400));
  }

  #[test]
  fn retries_share_gain_and_respect_peaks_in_padding() {
    for (peak, expected) in [(0.01, 0.063_095_73), (0.5, 0.02)] {
      let mut pcm = vec![0.01; samples(4000)];
      pcm[samples(3920)] = peak;
      let mut tokens = vec![token(240, 6, "."), token(3840, 7, "▁Next")];
      let mut cuts = Vec::new();
      recover(&pcm, &mut tokens, |clip, _| {
        cuts.push(clip.to_vec());
        Ok(sentence())
      })
      .unwrap();
      let [inner, padded] = &cuts[..] else { panic!("expected two retries") };
      assert!((inner[0] - expected).abs() < 1e-6);
      assert_eq!(inner, &padded[samples(240)..samples(3760)]);
      assert!(padded.iter().all(|x| x.abs() <= 1.));
      assert_eq!(pcm[samples(320)], 0.01);
    }
  }

  #[test]
  fn inserts_once_in_longest_gap_and_keeps_absolute_times() {
    let mut tokens = vec![token(0, 6, "."), token(2400, 7, "▁Stop."), token(6000, 8, "▁Next")];
    let mut lengths = Vec::new();
    recover(&vec![0.1; samples(6400)], &mut tokens, |clip, _| {
      lengths.push(clip.len());
      Ok(sentence())
    })
    .unwrap();
    assert_eq!(lengths, [samples(3520), samples(3920)]);
    assert_eq!(
      tokens.iter().map(|t| t.start_ms).collect::<Vec<_>>(),
      [0, 2400, 2560, 2800, 3120, 5200, 5440, 6000]
    );
  }

  #[test]
  fn ignores_pauses_partial_words_and_short_gaps() {
    let mut pcm = vec![0.005; samples(7200)];
    pcm[samples(2200)..].fill(0.1);
    let mut tokens = vec![
      token(0, 1, "."),
      token(2400, 2, "▁Go"),
      token(4400, 3, "ing."),
      token(5200, 4, "▁Home."),
      token(7200, 5, "s"),
    ];
    recover(&pcm, &mut tokens, |_, _| panic!("unexpected retry")).unwrap();
  }

  #[test]
  fn rejects_loops_and_words_confined_to_one_edge() {
    let pcm = vec![0.1; samples(3600)];
    let original = vec![token(0, 6, "."), token(3600, 7, "▁Next")];
    let mut tokens = original.clone();
    let mut repeated = sentence();
    repeated[2] = token(640, 1, "▁We");
    repeated[3] = token(2720, 2, "▁can");
    let mut late = sentence();
    for token in &mut late[..3] {
      token.start_ms += 1200;
    }
    for rejected in [repeated, late] {
      recover(&pcm, &mut tokens, |_, _| Ok(rejected.clone())).unwrap();
      assert_eq!(tokens, original);
    }
  }

  #[test]
  fn leaves_original_intact_on_disagreement_or_overlap() {
    let original = vec![token(0, 6, "."), token(3600, 7, "▁Next")];
    let mut tokens = original.clone();
    let mut retries = [sentence(), sentence()];
    retries[1][1] = token(320, 8, "▁will");
    let mut retries = retries.into_iter();
    let pcm = vec![0.1; samples(3600)];
    recover(&pcm, &mut tokens, |_, _| Ok(retries.next().unwrap())).unwrap();
    assert!(retries.next().is_none());
    assert_eq!(tokens, original);

    let mut overlap = sentence();
    overlap.last_mut().unwrap().start_ms = 3520;
    recover(&pcm, &mut tokens, |_, _| Ok(overlap.clone())).unwrap();
    assert_eq!(tokens, original);
  }
}
