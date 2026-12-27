// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::*;

#[test]
fn selection_tracks_permutation_and_rejects_ties() {
  assert_eq!(choose(Some(0.25), -20., None), Some(0));
  assert_eq!(choose(Some(-0.25), 20., None), Some(1));
  assert_eq!(choose(Some(0.1), -10., None), None);
  assert_eq!(choose(None, 4., None), None);
  assert_eq!(choose(None, -9., None), Some(1));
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

#[test]
fn joint_fit_restores_correlated_sources_with_different_gains_and_polarities() {
  let a = [0.1, -0.2, 0.25, 0.1];
  let b = [0.1, -0.1, 0.25, -0.2];
  let mix: [f32; 4] = std::array::from_fn(|i| a[i] + b[i]);
  let mut x = a.map(|v| v * (-500_000.));
  let mut y = b.map(|v| v * 0.01);
  let levels = restore_levels(&mix, &mut x, &mut y).unwrap();
  assert_eq!(levels, [energy(&x), energy(&y)]);
  for i in 0..4 {
    assert!((x[i] - a[i]).abs() < 1e-6);
    assert!((y[i] - b[i]).abs() < 1e-6);
  }
}

#[test]
fn joint_fit_rejects_silent_duplicate_and_non_finite_estimates() {
  for mut other in [[0., 0.], [-2., -4.], [1., 2.00001], [f32::INFINITY, 0.]] {
    assert!(restore_levels(&[0.1, 0.25], &mut [1., 2.], &mut other).is_none());
  }
}

#[test]
fn competitor_can_veto_but_cannot_assign_a_voice() {
  assert_eq!(choose(Some(0.25), 0., Some(0.08)), None);
  assert_eq!(choose(None, -12., Some(-0.2)), None);
  assert_eq!(choose(Some(-0.25), 0., Some(0.35)), Some(1));
  assert_eq!(choose(Some(0.25), 0., Some(0.04)), Some(0));
  assert_eq!(choose(None, 0., Some(0.9)), None);
}

#[test]
fn competitor_uses_clean_context_only_when_no_distant_reference_is_available() {
  let target = Turn { start_ms: 1400, end_ms: 1800, speaker: 0 };
  let other = Turn { start_ms: 1200, end_ms: 2000, speaker: 1 };
  let distant = Turn { start_ms: 2800, end_ms: 3800, speaker: 1 };
  let mut pcm = vec![0.125; 4000 * 16];
  pcm[samples(1400, 1800)].fill(0.75);
  pcm[samples(2800, 3800)].fill(0.25);
  let prepare_other = |turns: &[Turn]| prepare(&pcm, turns, target).unwrap().unwrap().competitor;
  assert_eq!(prepare_other(&[target, other]), vec![0.125; 400 * 16]);
  assert_eq!(prepare_other(&[target, other, distant]), vec![0.25; 1000 * 16]);
  assert!(prepare_other(&[target, Turn { end_ms: 1800, ..other }]).is_empty());
}

#[test]
fn weak_energy_match_abstains_without_strong_target_margin() {
  let power = 100.0;
  // Energy ratio < 0.1 (-10 dB) with weak or absent target advantage is rejected.
  assert!(weak_energy_match(0, Some(0.079), [9.9, 90.0], power));
  assert!(weak_energy_match(1, Some(-0.04), [90.0, 5.0], power));
  assert!(weak_energy_match(0, None, [5.0, 95.0], power));
  assert!(weak_energy_match(1, None, [95.0, 5.0], power));
  assert!(weak_energy_match(0, Some(f64::NAN), [5.0, 95.0], power));
  // Strong target cosine advantage (>= 0.08) preserves quiet outputs.
  assert!(!weak_energy_match(0, Some(0.08), [5.0, 95.0], power));
  assert!(!weak_energy_match(1, Some(-0.08), [95.0, 5.0], power));
  // Energy ratio >= 0.1 keeps timing-selected and weak-margin matches.
  assert!(!weak_energy_match(0, None, [10.0, 90.0], power));
  assert!(!weak_energy_match(0, Some(0.03), [10.0, 90.0], power));
  // Check sign convention: positive voice favors stem 0, so selecting stem 1 is negative advantage.
  assert!(weak_energy_match(1, Some(0.25), [95.0, 5.0], power));
}

#[test]
fn preflight_rejects_staggered_bursts_and_silent_overlaps_but_keeps_simultaneous() {
  let make_tone = |ms: usize, amp: f32| -> Vec<f32> {
    (0..ms * 16).map(|i| amp * (i as f32 * 0.17).sin()).collect()
  };

  // Staggered: 200 ms burst, 800 ms room-tone valley, 200 ms burst (1200 ms overlap).
  let mut staggered = vec![0.0; 2400 * 16];
  staggered[samples(600, 800)].copy_from_slice(&make_tone(200, 0.12));
  staggered[samples(800, 1600)].copy_from_slice(&make_tone(800, 0.01));
  staggered[samples(1600, 1800)].copy_from_slice(&make_tone(200, 0.10));
  let target = Turn { start_ms: 600, end_ms: 1800, speaker: 1 };
  let other = Turn { start_ms: 0, end_ms: 2400, speaker: 0 };
  assert!(prepare(&staggered, &[other, target], target).unwrap().is_none());

  // Gain invariance: scaling staggered audio up or down yields the same rejection.
  for gain in [0.05_f32, 0.5, 4.0] {
    let scaled: Vec<f32> = staggered.iter().map(|&v| v * gain).collect();
    assert!(prepare(&scaled, &[other, target], target).unwrap().is_none());
  }

  // Simultaneous speech with a normal 200 ms consonant/breath pause is accepted.
  let mut simultaneous = vec![0.0; 2400 * 16];
  simultaneous[samples(600, 1100)].copy_from_slice(&make_tone(500, 0.10));
  simultaneous[samples(1100, 1300)].copy_from_slice(&make_tone(200, 0.005));
  simultaneous[samples(1300, 1800)].copy_from_slice(&make_tone(500, 0.10));
  assert!(prepare(&simultaneous, &[other, target], target).unwrap().is_some());
  for gain in [0.05_f32, 0.5, 4.0] {
    let scaled: Vec<f32> = simultaneous.iter().map(|&v| v * gain).collect();
    assert!(prepare(&scaled, &[other, target], target).unwrap().is_some());
  }

  // Short genuine overlap (160 ms) inside a longer target turn is not dropped.
  let mut short_ov = make_tone(1200, 0.08);
  let long_target = Turn { start_ms: 200, end_ms: 1000, speaker: 1 };
  let brief_other = Turn { start_ms: 500, end_ms: 660, speaker: 0 };
  assert!(prepare(&short_ov, &[brief_other, long_target], long_target).unwrap().is_some());
  // Even a 160 ms target overlapping 160 ms of speech passes.
  let tiny_target = Turn { start_ms: 400, end_ms: 560, speaker: 1 };
  assert!(prepare(&short_ov, &[brief_other, tiny_target], tiny_target).unwrap().is_none());
  let short_other = Turn { start_ms: 200, end_ms: 1000, speaker: 0 };
  assert!(prepare(&short_ov, &[short_other, tiny_target], tiny_target).unwrap().is_some());

  // Silent overlap tail after active speech in the non-overlapping part is rejected.
  short_ov[samples(800, 1000)].fill(0.0);
  let silent_tail_other = Turn { start_ms: 800, end_ms: 1000, speaker: 0 };
  assert!(prepare(&short_ov, &[silent_tail_other, long_target], long_target).unwrap().is_none());

  // Single-frame transient/click inside an otherwise silent overlap is rejected.
  let mut click = vec![0.0; 1200 * 16];
  click[samples(500, 505)].fill(0.5);
  let click_other = Turn { start_ms: 400, end_ms: 700, speaker: 0 };
  let click_target = Turn { start_ms: 400, end_ms: 700, speaker: 1 };
  assert!(prepare(&click, &[click_other, click_target], click_target).unwrap().is_none());
}

#[test]
fn preflight_keeps_single_utterance_with_leading_silence_and_long_pause_between_sentences() {
  let make_tone = |ms: usize, amp: f32| -> Vec<f32> {
    (0..ms * 16).map(|i| amp * (i as f32 * 0.13).sin()).collect()
  };

  // Leading silence before a single speech burst has no interior valley separating two bursts.
  let mut lead_silence = vec![0.0; 2400 * 16];
  lead_silence[samples(1200, 1800)].copy_from_slice(&make_tone(600, 0.1));
  let target = Turn { start_ms: 600, end_ms: 1800, speaker: 1 };
  let other = Turn { start_ms: 0, end_ms: 2400, speaker: 0 };
  assert!(prepare(&lead_silence, &[other, target], target).unwrap().is_some());

  // Long genuine overlap (2000 ms) with a 500 ms mutual pause between two full 750 ms bursts.
  let mut two_phrases = vec![0.0; 2000 * 16];
  two_phrases[samples(0, 750)].copy_from_slice(&make_tone(750, 0.1));
  two_phrases[samples(1250, 2000)].copy_from_slice(&make_tone(750, 0.1));
  let t = Turn { start_ms: 0, end_ms: 2000, speaker: 1 };
  let o = Turn { start_ms: 0, end_ms: 2000, speaker: 0 };
  assert!(prepare(&two_phrases, &[o, t], t).unwrap().is_some());
}
