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
