// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::*;

#[test]
fn selection_tracks_permutation_and_rejects_ties() {
  assert_eq!(choose(Some(0.25), -20.), Some(0));
  assert_eq!(choose(Some(-0.25), 20.), Some(1));
  assert_eq!(choose(Some(0.1), -10.), None);
  assert_eq!(choose(None, 4.), None);
  assert_eq!(choose(None, -9.), Some(1));
}

#[test]
fn enrollment_never_contains_the_mixture_or_another_voice() {
  let turns = [
    Turn { start_ms: 0, end_ms: 3000, speaker: u32::MAX },
    Turn { start_ms: 1000, end_ms: 2000, speaker: 0 },
  ];
  let mut audio = vec![1.; 48000];
  audio[16000..].fill(-1.);
  assert_eq!(enrollment(&audio, &active_spans(&turns), u32::MAX, 2000..2500), vec![1.; 16000]);
}

#[test]
fn context_clips_at_both_edges_without_shifting_the_target() {
  let audio = vec![0.125; 16_000];
  let other = Turn { start_ms: 0, end_ms: 1000, speaker: 0 };
  for start_ms in [0, 800] {
    let target = Turn { start_ms, end_ms: start_ms + 200, speaker: 1 };
    let w = prepare(&audio, &[other, target], target).unwrap().unwrap();
    assert_eq!(w.audio.len(), 800 * 16);
    assert_eq!(w.region, if start_ms == 0 { 0..3200 } else { 9600..12800 });
    assert!(w.reference.is_empty());
  }
}

#[test]
fn invalid_timeline_is_an_error_but_ambiguous_audio_abstains() {
  let mut audio = vec![0.125; 16_000];
  let t = Turn { start_ms: 300, end_ms: 700, speaker: 1 };
  let other = Turn { start_ms: 0, end_ms: 1000, speaker: 2 };
  assert!(prepare(&audio, &[other], t).is_err());
  assert!(prepare(&audio[..15999], &[t, other], t).is_err());
  assert!(prepare(&audio, &[t, t], t).unwrap().is_none());
  let third = Turn { start_ms: 750, end_ms: 900, speaker: 3 };
  assert!(prepare(&audio, &[t, other, third], t).unwrap().is_none());
  audio.fill(0.);
  assert!(prepare(&audio, &[t, other], t).unwrap().is_none());
  audio[5000] = f32::NAN;
  assert!(prepare(&audio, &[t, other], t).is_err());
}
