// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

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
  assert_eq!(one, [WindowPlan { samples: 0..short.len(), cut_left_ms: None, cut_right_ms: None }]);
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
fn stream_bounds_buffer_to_one_wave() {
  let (base, window, lanes) = (800_000usize, 960_000usize, 8usize);
  let cap = stream_batch_cap(lanes, base, window);
  let one = lanes * base + window;
  assert_eq!(cap, one, "8 lanes x 60s window caps at one wave (~29.4 MB)");
  // Short windows keep the 2x default-window floor.
  assert_eq!(stream_batch_cap(2, 1_000, window), 2 * super::super::WINDOW_MS as usize * 16);

  // A wave runs once one full batch of lanes is ready or the buffer hits its cap.
  assert!(!stream_ready_to_run(lanes - 1, one - 1, lanes, cap));
  assert!(stream_ready_to_run(lanes, 0, lanes, cap));
  assert!(stream_ready_to_run(0, cap, lanes, cap));

  // A 43.6-minute upload (52 windows) flushes well before completion instead of accumulating.
  let long_upload_samples = (2615.9 * 16_000.0) as usize;
  assert!(cap < long_upload_samples, "one-wave cap must flush before full 2615.9s PCM");

  // `extend_stream_buf` stops geometric doubling at `cap` instead of jumping 15 MB -> 30.7 MB.
  let mut buf = Vec::with_capacity(2 * super::super::WINDOW_MS as usize * 16);
  buf.resize(buf.capacity(), 0.0);
  let chunk = vec![0.0f32; 16_000];
  extend_stream_buf(&mut buf, &chunk, cap);
  assert!(buf.capacity() <= cap, "capacity {} exceeded cap {cap}", buf.capacity());
  let capped = buf.capacity();
  while buf.len() < cap {
    let take = chunk.len().min(cap - buf.len());
    extend_stream_buf(&mut buf, &chunk[..take], cap);
  }
  assert_eq!(buf.capacity(), cap, "reaches exact one-wave cap without overshooting");
  assert!(buf.capacity() >= capped);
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
      Utterance { speaker: Some(1), start_ms: 1000, end_ms: 2000, text: "b".into(), tokens: 0..0 },
      Utterance { speaker: Some(2), start_ms: 2000, end_ms: 3000, text: "a2".into(), tokens: 0..0 },
      Utterance { speaker: Some(3), start_ms: 3000, end_ms: 3200, text: "s".into(), tokens: 0..0 },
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
      audio: Some(PlacementAudio::F32(&buf, 0)),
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
      audio: Some(PlacementAudio::F32(&buf, 0)),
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

#[test]
fn sample_buf_i16_matches_f32_and_shrinks_after_handoff() {
  let samples_i16: Vec<i16> =
    (0..(16_000 * 65)).map(|i| (((i * 37) % 10_000) as i16) - 5_000).collect();
  let samples_f32: Vec<f32> = samples_i16.iter().map(|&s| f32::from(s) / 32768.0).collect();

  let mut b_i16 = SampleBuf::Empty;
  let mut b_f32 = SampleBuf::Empty;
  let shrink_cap = 60_000 * 16 + 5_000 * 16;
  b_i16.push_owned_i16(samples_i16.clone(), None);
  b_f32.push_owned_f32(samples_f32.clone(), None);
  assert!(b_i16.is_i16());
  assert!(!b_f32.is_i16());

  // Window cuts and silence detection match identically between i16 and f32.
  let plans_i16 = cut_ready_buf(&b_i16, 0, 50_000 * 16, 5_000 * 16, 60_000 * 16, 0, true);
  let plans_f32 = cut_ready_buf(&b_f32, 0, 50_000 * 16, 5_000 * 16, 60_000 * 16, 0, true);
  assert_eq!(plans_i16, plans_f32);
  assert_eq!(b_i16.is_range_silent(&(0..16_000)), b_f32.is_range_silent(&(0..16_000)));

  // Simulate 2-window PendingPcm handoff shrinking down to 1 window + half.
  let mut oversized = SampleBuf::Empty;
  let mut v = Vec::with_capacity(2 * 60_000 * 16);
  v.resize(2 * 60_000 * 16, 123i16);
  oversized.push_owned_i16(v, None);
  oversized.drain_prefix(1_100_000, Some(shrink_cap));
  let SampleBuf::I16(inner) = oversized else { panic!("expected i16 buffer") };
  assert_eq!(inner.capacity(), shrink_cap);
}

struct MemWaveStore(Vec<u8>);

impl _WaveStore for MemWaveStore {
  fn write(&mut self, bytes: &[u8]) -> Result<u64> {
    let off = self.0.len() as u64;
    self.0.extend_from_slice(bytes);
    Ok(off)
  }

  fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<()> {
    let start = offset as usize;
    let end = start + dst.len();
    dst.copy_from_slice(&self.0[start..end]);
    Ok(())
  }

  fn reset(&mut self) -> Result<()> {
    self.0.clear();
    Ok(())
  }
}

#[test]
fn stored_span_capture_preserves_orig_len_ranking_and_i16_precision() {
  // 10 s of PCM16 audio: verify lossless i16 readback from `_WaveStore`, < 6 s ranking, and
  // preserving the first >= 6 s span to match `6f6d8de9`.
  let pcm_i16: Vec<i16> = (0..(10 * 16_000)).map(|i| (i % 1000) as i16).collect();
  let mut store = MemWaveStore(Vec::new());
  let offset = store.write(bytemuck::cast_slice(&pcm_i16)).unwrap();

  let seg = |spk, start_ms, end_ms| Segment {
    speaker: GlobalSpeaker(spk),
    start_ms,
    end_ms,
    text: String::new(),
    events: Vec::new(),
  };
  let mut r = SpanReservoir::new();
  let short_4s = vec![seg(1, 0, 4_000)];
  capture_clean_window_spans_stored(
    &mut r,
    &short_4s,
    &short_4s,
    &mut store,
    offset,
    pcm_i16.len(),
    true,
    0,
  )
  .unwrap();
  let longer_5s = vec![seg(1, 4_000, 9_000)];
  capture_clean_window_spans_stored(
    &mut r,
    &longer_5s,
    &longer_5s,
    &mut store,
    offset,
    pcm_i16.len(),
    true,
    0,
  )
  .unwrap();

  let clips = r.build_clips(1);
  assert_eq!(clips[0].clean_ms, 6_000);
  assert_eq!(clips[0].spans, vec![(4_000, 9_000), (0, 1_000)]);
  let got = r.clip_pcm(0);
  let mut want: Vec<f32> =
    pcm_i16[4_000 * 16..9_000 * 16].iter().map(|&s| f32::from(s) / 32768.0).collect();
  want.extend(pcm_i16[..1_000 * 16].iter().map(|&s| f32::from(s) / 32768.0));
  assert_eq!(got, want);

  // Full 6 s span keeps the first seen span, matching `6f6d8de9`.
  let first_6s = vec![seg(2, 0, 6_000)];
  let later_9s = vec![seg(2, 500, 9_500)];
  capture_clean_window_spans_stored(
    &mut r,
    &first_6s,
    &first_6s,
    &mut store,
    offset,
    pcm_i16.len(),
    true,
    0,
  )
  .unwrap();
  capture_clean_window_spans_stored(
    &mut r,
    &later_9s,
    &later_9s,
    &mut store,
    offset,
    pcm_i16.len(),
    true,
    0,
  )
  .unwrap();
  assert_eq!(r.build_clips(2)[1].spans, vec![(0, 6_000)]);
}
