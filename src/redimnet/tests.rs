// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::*;

#[test]
fn gelu_exact_matches_known_values() {
  assert!((gelu_exact(0.0) - 0.0).abs() < 1e-6);
  assert!((gelu_exact(1.0) - 0.841_344_7).abs() < 1e-5);
  assert!((gelu_exact(-1.0) - (-0.158_655_3)).abs() < 1e-5);
  assert!((gelu_exact(3.0) - 2.995_95).abs() < 1e-4);
}

#[test]
fn to1d_and_to2d_round_trip() {
  let orig: Vec<f32> = (0..2 * 3 * 4).map(|i| i as f32).collect();
  let flat = to1d(&orig, 2, 3, 4);
  assert_eq!(to2d(&flat, 2, 3, 4), orig);
}

#[test]
fn cluster_embeddings_merges_only_matching_voices() {
  let a1 = Some(vec![1.0, 0.0, 0.0]);
  let b1 = Some(vec![0.0, 1.0, 0.0]);
  let a2 = Some(vec![0.96, 0.28, 0.0]); // cos = 0.96 with a1
  let missing = None;
  let map = cluster_embeddings(&[a1, b1, a2, missing], 0.65);
  assert_eq!(map, vec![0, 1, 0, 3]);
}

#[test]
fn collect_clean_spans_drops_cross_speaker_overlaps() {
  let utterances = [
    Utterance { speaker: Some(0), start_ms: 0, end_ms: 2000, ..Default::default() },
    Utterance { speaker: Some(1), start_ms: 1500, end_ms: 3000, ..Default::default() },
    Utterance { speaker: Some(0), start_ms: 3000, end_ms: 5000, ..Default::default() },
    Utterance { speaker: Some(0), start_ms: 4000, end_ms: 6000, ..Default::default() },
  ];
  let events = [AcousticEvent { speaker: Some(2), start_ms: 0, end_ms: 500, label: "x".into() }];
  let table = SpeakerTable::from_slices(&utterances, &events);
  let spans = collect_clean_spans(&utterances, &table);
  assert_eq!(table.len(), 3);
  assert_eq!(spans[table.slot(0)], vec![(3000, 5000), (4000, 6000)]);
  assert!(spans[table.slot(1)].is_empty());
  assert!(spans[table.slot(2)].is_empty());
}

#[test]
fn unit_vec_rejects_empty_zero_and_non_finite() {
  for bad in [
    vec![],
    vec![0.0, 0.0],
    vec![1e-15, 0.0],
    vec![f32::NAN, 0.0],
    vec![f32::INFINITY, 0.0],
    vec![f32::NEG_INFINITY, 1.0],
  ] {
    assert!(UnitVec::from_raw(bad.clone(), "raw").is_err(), "expected raw reject for {bad:?}");
    assert!(UnitVec::from_normalized(&bad, "norm").is_err(), "expected norm reject for {bad:?}");
  }
  assert!(UnitVec::from_normalized(&[2.0, 0.0], "norm").is_err());

  let huge = UnitVec::from_raw(vec![f32::MAX, f32::MAX], "huge").unwrap();
  assert!((huge.cosine(&huge) - 1.0).abs() < 1e-6);
  assert!(huge.into_vec().iter().all(|x| x.is_finite()));
}

#[test]
fn relink_handles_sparse_and_huge_speaker_ids() {
  let model = synthetic_embedder();
  let pcm = vec![0.0f32; 16_000 * 2];
  let mut utterances = vec![
    Utterance { speaker: Some(u32::MAX - 1), start_ms: 0, end_ms: 500, ..Default::default() },
    Utterance { speaker: Some(1_000_000), start_ms: 600, end_ms: 1_100, ..Default::default() },
  ];
  let mut events = vec![AcousticEvent {
    speaker: Some(u32::MAX),
    start_ms: 1_200,
    end_ms: 1_500,
    label: "x".into(),
  }];
  let ((before, after), profiles) =
    relink_speakers(&model, &pcm, &mut utterances, &mut events, DEFAULT_CLUSTER_COS, true).unwrap();
  assert_eq!((before, after), (2, 2));
  assert_eq!(profiles.len(), 3);
  assert_eq!(utterances[0].speaker, Some(0));
  assert_eq!(utterances[1].speaker, Some(1));
  assert_eq!(events[0].speaker, Some(2));

  let mut reservoir = SpanReservoir::new();
  reservoir.push(u32::MAX - 1, 0, 500, &pcm[..8_000]);
  reservoir.push(u32::MAX, 1_200, 1_500, &pcm[..4_800]);
  let mut u2 = vec![
    Utterance { speaker: Some(u32::MAX - 1), start_ms: 0, end_ms: 500, ..Default::default() },
    Utterance { speaker: Some(1_000_000), start_ms: 600, end_ms: 1_100, ..Default::default() },
  ];
  let mut e2 = vec![AcousticEvent {
    speaker: Some(u32::MAX),
    start_ms: 1_200,
    end_ms: 1_500,
    label: "x".into(),
  }];
  let ((b2, a2), p2) =
    relink_from_reservoir(&model, &reservoir, &mut u2, &mut e2, DEFAULT_CLUSTER_COS, true).unwrap();
  assert_eq!((b2, a2), (2, 2));
  assert_eq!(p2.len(), 3);
  assert_eq!(u2[0].speaker, Some(0));
  assert_eq!(u2[1].speaker, Some(1));
  assert_eq!(e2[0].speaker, Some(2));
}

#[test]
fn fold_depthwise_affine_preserves_output() {
  let mut dw = vec![1.0, -2.0, 0.5, 3.0];
  let mut dwb = vec![0.25, -0.5];
  let scale = [2.0, -3.0];
  let shift = [1.0, 0.5];
  let (x0, x1) = ([4.0, 1.0], [-1.0, 2.0]);
  let want0 = (x0[0] * dw[0] + x1[0] * dw[2] + dwb[0]) * scale[0] + shift[0];
  let want1 = (x0[1] * dw[1] + x1[1] * dw[3] + dwb[1]) * scale[1] + shift[1];
  fold_depthwise_affine(&mut dw, &mut dwb, &scale, &shift);
  let got0 = x0[0] * dw[0] + x1[0] * dw[2] + dwb[0];
  let got1 = x0[1] * dw[1] + x1[1] * dw[3] + dwb[1];
  assert!((got0 - want0).abs() < 1e-6);
  assert!((got1 - want1).abs() < 1e-6);
}

#[test]
fn weighted_profiles_merge_and_track_min_pair_cos() {
  // Post-remap utterances: raw 0 and 1 merged into canonical 0; raw 2 compacted to canonical 1.
  let utterances = vec![
    Utterance { speaker: Some(0), start_ms: 0, end_ms: 3000, ..Default::default() },
    Utterance { speaker: Some(0), start_ms: 3000, end_ms: 4000, ..Default::default() },
    Utterance { speaker: Some(0), start_ms: 4000, end_ms: 5000, ..Default::default() },
    Utterance { speaker: Some(1), start_ms: 5000, end_ms: 5500, ..Default::default() },
  ];
  let table = SpeakerTable::from_slices(
    &[
      Utterance { speaker: Some(0), ..Default::default() },
      Utterance { speaker: Some(1), ..Default::default() },
      Utterance { speaker: Some(2), ..Default::default() },
    ],
    &[],
  );
  let raw_speech_ms = [3000, 2000, 500];
  let raw_embs = [Some(vec![1.0, 0.0, 0.0]), Some(vec![0.6, 0.8, 0.0]), None];
  let raw_clean_ms = [3000, 1000, 0];
  let raw_spans = [vec![(0, 3000)], vec![(3000, 4000)], Vec::new()];
  let remap = [0u32, 0, 2];
  let dense = HashMap::from([(0u32, 0u32), (2u32, 1u32)]);
  let profiles = build_speaker_profiles(
    &utterances,
    SpeakerObservations {
      table: &table,
      raw_speech_ms: &raw_speech_ms,
      raw_embs: raw_embs.to_vec(),
      raw_clean_ms: &raw_clean_ms,
      raw_spans: raw_spans.to_vec(),
    },
    &remap,
    &dense,
  );
  assert_eq!(profiles.len(), 2);
  assert_eq!(profiles[0].id, 0);
  assert_eq!(profiles[0].speech_ms, 5000);
  assert_eq!(profiles[0].clean_ms, 4000);
  assert_eq!(profiles[0].merged_from, 2);
  assert!((profiles[0].min_pair_cos.unwrap() - 0.6).abs() < 1e-6);
  assert_eq!(profiles[0].members.len(), 2);
  assert_eq!(profiles[0].members[0].spans, vec![(0, 3000)]);
  assert_eq!(profiles[0].members[0].speech_ms, 3000);
  assert_eq!(profiles[0].members[1].spans, vec![(3000, 4000)]);
  assert_eq!(profiles[0].members[1].speech_ms, 2000);
  let e = profiles[0].embedding.as_ref().unwrap();
  // Weighted mean: 3000*[1,0,0] + 1000*[0.6,0.8,0] = [3.6, 0.8, 0], L2-normalized.
  let norm = (3.6f32 * 3.6 + 0.8 * 0.8).sqrt();
  assert!((e[0] - 3.6 / norm).abs() < 1e-5);
  assert!((e[1] - 0.8 / norm).abs() < 1e-5);
  assert_eq!(profiles[1].id, 1);
  assert_eq!(profiles[1].speech_ms, 500);
  assert_eq!(profiles[1].clean_ms, 0);
  assert_eq!(profiles[1].merged_from, 1);
  assert_eq!(profiles[1].min_pair_cos, None);
  assert!(profiles[1].embedding.is_none());
}

#[test]
fn build_speaker_profiles_moves_members_and_preserves_order() {
  // Raw slots 0, 1, 2 merge into canonical 0; slot 3 maps to canonical 1 (no embedding).
  // Slot 2 has no embedding and out-of-order spans on slot 1 exercise span sorting and
  // deterministic member ordering `(first_span_start, Reverse(speech_ms))`.
  let utterances = vec![
    Utterance { speaker: Some(0), start_ms: 0, end_ms: 6000, ..Default::default() },
    Utterance { speaker: Some(1), start_ms: 6000, end_ms: 7000, ..Default::default() },
  ];
  let table = SpeakerTable::from_slices(
    &[
      Utterance { speaker: Some(10), ..Default::default() },
      Utterance { speaker: Some(20), ..Default::default() },
      Utterance { speaker: Some(30), ..Default::default() },
      Utterance { speaker: Some(40), ..Default::default() },
    ],
    &[],
  );
  let e0 = vec![1.0f32, 0.0, 0.0];
  let e1 = vec![0.0f32, 1.0, 0.0];
  let raw_speech_ms = [1500, 2500, 2000, 1000];
  let raw_clean_ms = [1000, 3000, 0, 0];
  let raw_embs = vec![Some(e0.clone()), Some(e1.clone()), None, None];
  let raw_spans = vec![vec![(500, 1500)], vec![(4000, 5000), (500, 2500)], Vec::new(), Vec::new()];
  let remap = [0u32, 0, 0, 3];
  let dense = HashMap::from([(0u32, 0u32), (3u32, 1u32)]);

  let profiles = build_speaker_profiles(
    &utterances,
    SpeakerObservations {
      table: &table,
      raw_speech_ms: &raw_speech_ms,
      raw_embs,
      raw_clean_ms: &raw_clean_ms,
      raw_spans,
    },
    &remap,
    &dense,
  );
  assert_eq!(profiles.len(), 2);
  let p0 = &profiles[0];
  assert_eq!(p0.id, 0);
  assert_eq!(p0.speech_ms, 6000);
  assert_eq!(p0.clean_ms, 4000);
  assert_eq!(p0.merged_from, 3);
  assert!((p0.min_pair_cos.unwrap() - 0.0).abs() < 1e-6);
  // Weighted mean: 1000*[1,0,0] + 3000*[0,1,0] -> normalized [1,3,0]/sqrt(10).
  let norm = 10.0f32.sqrt();
  let merged = p0.embedding.as_ref().unwrap();
  assert!((merged[0] - 1.0 / norm).abs() < 1e-6);
  assert!((merged[1] - 3.0 / norm).abs() < 1e-6);
  assert_eq!(merged[2], 0.0);

  // Slot 1 and slot 0 both start at 500 ms; slot 1 has more speech_ms (2500 > 1500), slot 2 last.
  assert_eq!(p0.members.len(), 3);
  assert_eq!(p0.members[0].spans, vec![(500, 2500), (4000, 5000)]);
  assert_eq!(p0.members[0].embedding.as_deref(), Some(e1.as_slice()));
  assert_eq!(p0.members[1].spans, vec![(500, 1500)]);
  assert_eq!(p0.members[1].embedding.as_deref(), Some(e0.as_slice()));
  assert!(p0.members[2].spans.is_empty());
  assert_eq!(p0.members[2].speech_ms, 2000);
  assert!(p0.members[2].embedding.is_none());

  let p1 = &profiles[1];
  assert_eq!(p1.id, 1);
  assert_eq!(p1.speech_ms, 1000);
  assert_eq!(p1.clean_ms, 0);
  assert_eq!(p1.merged_from, 1);
  assert_eq!(p1.min_pair_cos, None);
  assert!(p1.embedding.is_none());
}

fn det_vec(seed: &mut u64, len: usize, scale: f32) -> Vec<f32> {
  (0..len)
    .map(|_| {
      *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      let v = ((*seed >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5;
      v * scale
    })
    .collect()
}

fn det_linear(seed: &mut u64, in_dim: usize, out_dim: usize) -> Linear {
  let raw = det_vec(seed, in_dim * out_dim, 0.05);
  let w = cpu::gemm::panels(&raw, in_dim, out_dim, in_dim, in_dim, false);
  let b = det_vec(seed, out_dim, 0.05);
  Linear { in_dim, out_dim, w, b }
}

fn det_ln(seed: &mut u64, dim: usize) -> LayerNorm {
  LayerNorm {
    w: det_vec(seed, dim, 0.1).into_iter().map(|v| 1.0 + v).collect(),
    b: det_vec(seed, dim, 0.02),
  }
}

fn det_tc(seed: &mut u64, cf: usize, tc_h: usize) -> TimeContext {
  TimeContext {
    red: det_linear(seed, cf, tc_h),
    ln: det_ln(seed, tc_h),
    cx: std::array::from_fn(|i| {
      let k = CX_KERNELS[i];
      ConvNeXt1d {
        k,
        dw: det_vec(seed, k * tc_h, 0.05),
        dwb: det_vec(seed, tc_h, 0.05),
        pw: det_linear(seed, tc_h, tc_h),
      }
    }),
    att: AttnBlock {
      q: det_linear(seed, tc_h, tc_h),
      k: det_linear(seed, tc_h, tc_h),
      v: det_linear(seed, tc_h, tc_h),
      o: det_linear(seed, tc_h, tc_h),
      ln1: det_ln(seed, tc_h),
      ff1: det_linear(seed, tc_h, tc_h),
      ff2: det_linear(seed, tc_h, tc_h),
      ln2: det_ln(seed, tc_h),
    },
    exp: det_linear(seed, tc_h, cf),
  }
}

fn synthetic_embedder() -> SpeakerEmbedder {
  let mut seed = 0x5eed_cafe_1234_5678u64;
  let base_c = 2; // A single channel would make the normalized stem constant.
  let base_f = N_MELS;
  let cf = base_c * base_f;
  let stem = Stem {
    w: det_vec(&mut seed, 9 * base_c, 0.05),
    b: det_vec(&mut seed, base_c, 0.05),
    ln: det_ln(&mut seed, base_c),
  };
  // Stage 0: kt=2, proj=Some, 1 ResBlock; exercises downsampling, projection, and upsampling.
  let s0_hc = 4;
  let s0_kf = base_f;
  let s0_kt = 2;
  let s0 = Stage {
    agg: det_vec(&mut seed, cf, 0.5),
    in_c: base_c,
    in_f: base_f,
    out_f: 1,
    hc: s0_hc,
    kf: s0_kf,
    kt: s0_kt,
    down_w: pack_down_w(
      &det_vec(&mut seed, s0_kf * s0_kt * base_c * s0_hc, 0.05),
      base_c,
      s0_hc,
      s0_kf * s0_kt,
    ),
    down_b: det_vec(&mut seed, s0_hc, 0.05),
    blocks: vec![ResBlock {
      hc: s0_hc,
      dw1: det_vec(&mut seed, 9 * s0_hc, 0.05),
      pw1: det_linear(&mut seed, s0_hc, s0_hc),
      bn1_scale: det_vec(&mut seed, s0_hc, 0.1).into_iter().map(|v| 1.0 + v).collect(),
      bn1_shift: det_vec(&mut seed, s0_hc, 0.05),
      dw2: det_vec(&mut seed, 9 * s0_hc, 0.05),
      pw2: det_linear(&mut seed, s0_hc, s0_hc),
    }],
    proj: Some(det_linear(&mut seed, s0_hc, cf)),
    tc: det_tc(&mut seed, cf, 4),
  };
  // Stage 1: kt=1, proj=None, 0 ResBlocks; writes the convolution directly to the skip output.
  let s1_hc = cf;
  let s1 = Stage {
    agg: det_vec(&mut seed, 2 * cf, 0.5),
    in_c: cf,
    in_f: 1,
    out_f: 1,
    hc: s1_hc,
    kf: 1,
    kt: 1,
    down_w: pack_down_w(&det_vec(&mut seed, cf * s1_hc, 0.05), cf, s1_hc, 1),
    down_b: det_vec(&mut seed, s1_hc, 0.05),
    blocks: Vec::new(),
    proj: None,
    tc: det_tc(&mut seed, cf, 4),
  };
  let final_f = 1;
  let pool_dim = HEAD_OUT * final_f;
  SpeakerEmbedder {
    preemph: 0.97,
    base_c,
    base_f,
    cf,
    mel_dft: det_vec(&mut seed, N_FREQ * 2 * WIN_LEN, 0.02),
    mel_bank: det_vec(&mut seed, N_MELS * N_FREQ, 0.05).into_iter().map(f32::abs).collect(),
    stem,
    stages: vec![s0, s1],
    fin_agg: det_vec(&mut seed, 3 * cf, 0.5),
    head: det_linear(&mut seed, cf, HEAD_OUT),
    pool_l1: det_linear(&mut seed, pool_dim * 3, 128),
    pool_l2: det_linear(&mut seed, 128, pool_dim),
    emb_bn_scale: det_vec(&mut seed, pool_dim * 2, 0.1).into_iter().map(|v| 1.0 + v).collect(),
    emb_bn_shift: det_vec(&mut seed, pool_dim * 2, 0.05),
    emb: det_linear(&mut seed, pool_dim * 2, EMB_DIM),
    final_f,
    pool_dim,
    gpu: None,
  }
}

#[test]
fn embed_with_scratch_matches_embed_and_jobs_preserve_order() {
  let model = synthetic_embedder();
  let mut seed = 0x1234_5678_9abc_def0u64;
  // Varying lengths (long -> short -> medium) exercise buffer reuse and stale-data resets.
  let clips = [
    det_vec(&mut seed, 6_400, 0.5),
    det_vec(&mut seed, 2_000, 0.5),
    det_vec(&mut seed, 4_800, 0.5),
    det_vec(&mut seed, 3_200, 0.5),
  ];
  let want: Vec<Vec<f32>> = clips.iter().map(|c| model.embed(c).unwrap()).collect();

  let mut sc = EmbedScratch::default();
  for (clip, w) in clips.iter().zip(&want) {
    let got = model.embed_with_scratch(clip, &mut sc).unwrap();
    assert_eq!(
      got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
  }

  // Sparse raw speaker indices verify deterministic slot placement with >= 2 parallel jobs.
  let jobs = vec![
    (0usize, clips[0].clone()),
    (2, clips[1].clone()),
    (3, clips[2].clone()),
    (5, clips[3].clone()),
  ];
  let mut embs: Vec<Option<Vec<f32>>> = vec![None; 6];
  embed_jobs(&model, &jobs, &mut embs).unwrap();
  assert!(embs[1].is_none());
  assert!(embs[4].is_none());
  for (slot, w) in [0usize, 2, 3, 5].into_iter().zip(&want) {
    let got = embs[slot].as_ref().unwrap();
    assert_eq!(
      got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
  }

  // Single-job path also preserves exact parity.
  let mut single: Vec<Option<Vec<f32>>> = vec![None; 2];
  embed_jobs(&model, &[(1, clips[1].clone())], &mut single).unwrap();
  assert!(single[0].is_none());
  assert_eq!(
    single[1].as_ref().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    want[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
  );
}

fn load_wav(path: &str) -> Vec<f32> {
  let bytes = std::fs::read(path).expect("read wav");
  let mut off = 12usize;
  while off + 8 <= bytes.len() {
    let id = &bytes[off..off + 4];
    let sz = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
    off += 8;
    if id == b"data" {
      return bytes[off..off + sz]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i16::from_le_bytes(c) as f32 / 32768.0)
        .collect();
    }
    off += sz + (sz & 1);
  }
  panic!("no data chunk in {path}");
}
fn real_paths() -> (String, String) {
  let home = std::env::var("HOME").unwrap();
  let model_path = format!(
    "{home}/.cache/huggingface/hub/models--Soothsayer-CK--redimnet2-plus/snapshots/387b035792d573e32a44a0666f059bdf888d6b0c/redimnet2-plus-F32.gguf"
  );
  let local_samples = format!("{}/3rd/transcribe.cpp/samples", env!("CARGO_MANIFEST_DIR"));
  let samples_dir = if Path::new(&local_samples).exists() {
    local_samples
  } else {
    format!("{home}/projects/wavo/3rd/transcribe.cpp/samples")
  };
  (model_path, samples_dir)
}

#[test]
#[ignore]
fn real_model_separates_speakers() {
  let (model_path, samples_dir) = real_paths();
  let t0 = std::time::Instant::now();
  let model = SpeakerEmbedder::load(&model_path).expect("load redimnet");
  eprintln!("load: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
  let samples: Vec<(&str, Vec<f32>)> = [
    ("jfk", "jfk.wav"),
    ("ru", "ru-long.wav"),
    ("de", "german.wav"),
    ("en", "fleurs-en.wav"),
    ("fr", "fleurs-fr.wav"),
  ]
  .into_iter()
  .map(|(k, f)| (k, load_wav(&format!("{samples_dir}/{f}"))))
  .collect();
  let t1 = std::time::Instant::now();
  let e_jfk1 = model.embed(&samples[0].1[..16_000 * 4]).expect("jfk1");
  let dt1 = t1.elapsed().as_secs_f64() * 1e3;
  let e_jfk2 = model.embed(&samples[0].1[16_000 * 5..16_000 * 9]).expect("jfk2");
  let e_ru1 = model.embed(&samples[1].1[16_000 * 5..16_000 * 9]).expect("ru1");
  let e_ru2 = model.embed(&samples[1].1[16_000 * 12..16_000 * 16]).expect("ru2");
  let e_de1 = model.embed(&samples[2].1[..16_000 * 4]).expect("de1");
  let e_de2 = model.embed(&samples[2].1[16_000 * 8..16_000 * 12]).expect("de2");
  let e_en = model.embed(&samples[3].1[..16_000 * 4]).expect("en");
  let e_fr = model.embed(&samples[4].1[..16_000 * 4]).expect("fr");
  let same_jfk = cosine(&e_jfk1, &e_jfk2);
  let same_ru = cosine(&e_ru1, &e_ru2);
  let same_de = cosine(&e_de1, &e_de2);
  let diffs = [
    ("jfk-ru", cosine(&e_jfk1, &e_ru1)),
    ("jfk-de", cosine(&e_jfk1, &e_de1)),
    ("jfk-en", cosine(&e_jfk1, &e_en)),
    ("jfk-fr", cosine(&e_jfk1, &e_fr)),
    ("ru-de", cosine(&e_ru1, &e_de1)),
    ("ru-en", cosine(&e_ru1, &e_en)),
    ("ru-fr", cosine(&e_ru1, &e_fr)),
    ("de-en", cosine(&e_de1, &e_en)),
    ("de-fr", cosine(&e_de1, &e_fr)),
    ("en-fr", cosine(&e_en, &e_fr)),
  ];
  let min_same = same_jfk.min(same_ru).min(same_de);
  let max_diff = diffs.iter().map(|d| d.1).fold(f64::NEG_INFINITY, f64::max);
  eprintln!(
    "embed(4s): {dt1:.1} ms | same_jfk={same_jfk:.4} same_ru={same_ru:.4} same_de={same_de:.4} | max_diff={max_diff:.4}"
  );
  for (pair, c) in diffs {
    eprintln!("  {pair:8} = {c:.4}");
  }
  assert!(min_same > 0.60, "same speaker cosine too low: {min_same}");
  assert!(max_diff < 0.20, "different speaker cosine too high: {max_diff}");

  // End-to-end relink_speakers test: scrambled IDs [0, 1, 2, 3] for [jfk1, ru1, jfk2, ru2]
  // must collapse cleanly back to [0, 1, 0, 1].
  let mut mix = Vec::with_capacity(16_000 * 16);
  mix.extend_from_slice(&samples[0].1[..16_000 * 4]);
  mix.extend_from_slice(&samples[1].1[16_000 * 5..16_000 * 9]);
  mix.extend_from_slice(&samples[0].1[16_000 * 5..16_000 * 9]);
  mix.extend_from_slice(&samples[1].1[16_000 * 12..16_000 * 16]);
  let mut t = Transcript {
    utterances: vec![
      crate::Utterance {
        speaker: Some(0),
        start_ms: 0,
        end_ms: 4_000,
        text: "jfk1".into(),
        tokens: 0..0,
      },
      crate::Utterance {
        speaker: Some(1),
        start_ms: 4_000,
        end_ms: 8_000,
        text: "ru1".into(),
        tokens: 0..0,
      },
      crate::Utterance {
        speaker: Some(2),
        start_ms: 8_000,
        end_ms: 12_000,
        text: "jfk2".into(),
        tokens: 0..0,
      },
      crate::Utterance {
        speaker: Some(3),
        start_ms: 12_000,
        end_ms: 16_000,
        text: "ru2".into(),
        tokens: 0..0,
      },
    ],
    ..Default::default()
  };
  let (before, after) = model.relink(&mix, &mut t).unwrap();
  eprintln!("relink: {before} -> {after} speakers");
  assert_eq!((before, after), (4, 2));
  assert_eq!(
    t.utterances.iter().map(|u| u.speaker).collect::<Vec<_>>(),
    [Some(0), Some(1), Some(0), Some(1)]
  );
}

#[test]
#[ignore]
fn real_model_gpu_matches_cpu() {
  fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
  }
  fn assert_unit(emb: &[f32], label: &str) {
    assert_eq!(emb.len(), EMB_DIM, "{label}: unexpected embedding dim");
    assert!(emb.iter().all(|v| v.is_finite()), "{label}: non-finite embedding");
    let norm = emb.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "{label}: norm={norm:.6}");
  }

  let (model_path, samples_dir) = real_paths();
  let cpu_model =
    SpeakerEmbedder::_load_with(&model_path, crate::Backend::Cpu).expect("load redimnet cpu");
  let gpu_model =
    SpeakerEmbedder::_load_with(&model_path, crate::Backend::Gpu).expect("load redimnet gpu");
  assert!(cpu_model.gpu.is_none(), "expected CPU model without GPU encoder");
  assert!(!cpu_model.stages.is_empty(), "expected CPU backbone weights retained");
  assert!(gpu_model.gpu.is_some(), "expected GPU encoder active");
  assert!(gpu_model.stages.is_empty(), "expected CPU backbone weights released on GPU");
  assert_eq!(gpu_model.embedding_workers(16_000 * 4), 1);

  let jfk = load_wav(&format!("{samples_dir}/jfk.wav"));
  let ru = load_wav(&format!("{samples_dir}/ru-long.wav"));
  let de = load_wav(&format!("{samples_dir}/german.wav"));
  let en = load_wav(&format!("{samples_dir}/fleurs-en.wav"));
  let fr = load_wav(&format!("{samples_dir}/fleurs-fr.wav"));

  let clips: [(&str, &[f32]); 8] = [
    ("jfk1", &jfk[..16_000 * 4]),
    ("jfk2", &jfk[16_000 * 5..16_000 * 9]),
    ("ru1", &ru[16_000 * 5..16_000 * 9]),
    ("ru2", &ru[16_000 * 12..16_000 * 16]),
    ("de1", &de[..16_000 * 4]),
    ("de2", &de[16_000 * 8..16_000 * 12]),
    ("en", &en[..16_000 * 4]),
    ("fr", &fr[..16_000 * 4]),
  ];

  let mut cpu_embs = Vec::with_capacity(clips.len());
  let mut gpu_embs = Vec::with_capacity(clips.len());
  for (name, pcm) in clips {
    let ce = cpu_model.embed(pcm).expect("cpu embed");
    let ge = gpu_model.embed(pcm).expect("gpu embed");
    assert_unit(&ce, name);
    assert_unit(&ge, name);
    let cos = cosine(&ce, &ge);
    let diff = max_abs_diff(&ce, &ge);
    eprintln!("{name:6} cos={cos:.6} max_abs={diff:.9}");
    assert!(cos > 0.9999, "{name}: CPU/GPU cosine too low: {cos:.6} (max_abs={diff:.9})");
    cpu_embs.push(Some(ce));
    gpu_embs.push(Some(ge));
  }

  let cpu_clusters = cluster_embeddings(&cpu_embs, DEFAULT_CLUSTER_COS);
  let gpu_clusters = cluster_embeddings(&gpu_embs, DEFAULT_CLUSTER_COS);
  eprintln!("clusters cpu={cpu_clusters:?} gpu={gpu_clusters:?}");
  assert_eq!(cpu_clusters, [0, 0, 2, 2, 4, 4, 6, 7], "unexpected CPU reference clusters");
  assert_eq!(gpu_clusters, cpu_clusters, "CPU/GPU clustering diverged");

  // Short -> long -> short -> short exercises GPU workspace growth, stale-tail reuse,
  // and cached frame metadata alongside EmbedScratch reuse.
  let short = &ru[..16_000 * 3 / 2];
  let long = &ru[..16_000 * 10];
  let mut cpu_sc = EmbedScratch::default();
  let mut gpu_sc = EmbedScratch::default();
  let short_cpu = cpu_model.embed_clip(short, &mut cpu_sc).expect("cpu short");
  let long_cpu = cpu_model.embed_clip(long, &mut cpu_sc).expect("cpu long");
  let short_gpu1 = gpu_model.embed_clip(short, &mut gpu_sc).expect("gpu short1");
  let long_gpu = gpu_model.embed_clip(long, &mut gpu_sc).expect("gpu long");
  let short_gpu2 = gpu_model.embed_clip(short, &mut gpu_sc).expect("gpu short2");
  let short_gpu3 = gpu_model.embed_clip(short, &mut gpu_sc).expect("gpu short3");
  for (label, emb) in [
    ("short_cpu", &short_cpu),
    ("long_cpu", &long_cpu),
    ("short_gpu1", &short_gpu1),
    ("long_gpu", &long_gpu),
    ("short_gpu2", &short_gpu2),
    ("short_gpu3", &short_gpu3),
  ] {
    assert_unit(emb, label);
  }
  for (label, ce, ge) in [
    ("short1", &short_cpu, &short_gpu1),
    ("long", &long_cpu, &long_gpu),
    ("short2", &short_cpu, &short_gpu2),
    ("short3", &short_cpu, &short_gpu3),
  ] {
    let cos = cosine(ce, ge);
    let diff = max_abs_diff(ce, ge);
    eprintln!("reuse {label:6} cos={cos:.6} max_abs={diff:.9}");
    assert!(cos > 0.9999, "reuse {label}: CPU/GPU cosine too low: {cos:.6} (max_abs={diff:.9})");
  }
  let reuse_diff2 = max_abs_diff(&short_gpu1, &short_gpu2);
  let reuse_diff3 = max_abs_diff(&short_gpu1, &short_gpu3);
  eprintln!("gpu short repeat max_abs: after_long={reuse_diff2:.6} same_t={reuse_diff3:.6}");
  assert!(reuse_diff2 < 1e-5, "gpu short drift after long reuse: {reuse_diff2:.6}");
  assert!(reuse_diff3 < 1e-5, "gpu short drift on repeated same length: {reuse_diff3:.6}");

  let mut mix = Vec::with_capacity(16_000 * 16);
  mix.extend_from_slice(clips[0].1);
  mix.extend_from_slice(clips[2].1);
  mix.extend_from_slice(clips[1].1);
  mix.extend_from_slice(clips[3].1);
  let make_tx = || Transcript {
    utterances: [
      (0, 0, 4_000, "jfk1"),
      (1, 4_000, 8_000, "ru1"),
      (2, 8_000, 12_000, "jfk2"),
      (3, 12_000, 16_000, "ru2"),
    ]
    .into_iter()
    .map(|(spk, start_ms, end_ms, text)| Utterance {
      speaker: Some(spk),
      start_ms,
      end_ms,
      text: text.into(),
      tokens: 0..0,
    })
    .collect(),
    ..Default::default()
  };
  let mut cpu_tx = make_tx();
  let mut gpu_tx = make_tx();
  let cpu_counts = cpu_model.relink(&mix, &mut cpu_tx).expect("cpu relink");
  let gpu_counts = gpu_model.relink(&mix, &mut gpu_tx).expect("gpu relink");
  assert_eq!(cpu_counts, (4, 2));
  assert_eq!(gpu_counts, cpu_counts);
  let cpu_ids: Vec<_> = cpu_tx.utterances.iter().map(|u| u.speaker).collect();
  let gpu_ids: Vec<_> = gpu_tx.utterances.iter().map(|u| u.speaker).collect();
  assert_eq!(cpu_ids, [Some(0), Some(1), Some(0), Some(1)]);
  assert_eq!(gpu_ids, cpu_ids);
}

#[test]
fn changes_follow_local_voices_across_label_resets() {
  use ChangeConfidence::{Corroborated, Tentative};
  use SpeakerChange::{Different, Same};

  use crate::Turn;

  let model = synthetic_embedder();
  let pcm = vec![0.0; 16_000 * 8];
  let lines = [0, 1, 1, 2].map(|s| Utterance { speaker: Some(s), ..Default::default() });
  let lines: Vec<_> = (0..)
    .zip(lines)
    .map(|(i, u)| Utterance { start_ms: i * 2000, end_ms: (i + 1) * 2000, ..u })
    .collect();
  let turns = [
    Turn { start_ms: 6000, end_ms: 8000, speaker: 17 },
    Turn { start_ms: 4000, end_ms: 6000, speaker: 99 },
    Turn { start_ms: 0, end_ms: 4000, speaker: 17 },
  ];
  assert_eq!(
    model.speaker_changes(&pcm, &lines, &turns).unwrap(),
    [Same(Tentative), Different(Tentative), Different(Corroborated)]
  );
}

#[test]
fn changes_keep_replies_and_abstain_without_evidence() {
  use ChangeConfidence::Tentative;
  use SpeakerChange::{Different, Unknown};

  use crate::Turn;

  let model = synthetic_embedder();
  let pcm = vec![0.0; 16_000 * 4];
  let mut lines = [
    Utterance { start_ms: 0, end_ms: 900, text: "Ready?".into(), ..Default::default() },
    Utterance { start_ms: 1000, end_ms: 1200, text: "Yes.".into(), ..Default::default() },
    Utterance { start_ms: 1100, end_ms: 1900, ..Default::default() },
  ];
  assert_eq!(model.speaker_changes(&pcm, &lines, &[]).unwrap(), [Unknown, Unknown]);
  for (line, s) in lines.iter_mut().zip([7, 8, 7]) {
    line.speaker = Some(s);
  }
  let turns = [Turn { start_ms: 0, end_ms: 2000, speaker: 0 }];
  assert_eq!(model.speaker_changes(&pcm, &lines, &turns).unwrap(), [Different(Tentative); 2]);
  assert!(model.speaker_changes(&pcm, &[], &turns).unwrap().is_empty());
  assert!(model.speaker_changes(&pcm, &lines[..1], &turns).unwrap().is_empty());
  assert!(model.speaker_changes(&pcm[..16_000], &lines, &turns).is_err());
  lines.swap(0, 1);
  assert!(model.speaker_changes(&pcm, &lines, &turns).is_err());
}

#[test]
fn short_interruption_survives_on_both_sides_even_without_punctuation() {
  use ChangeConfidence::Tentative;
  use SpeakerChange::Different;
  let model = synthetic_embedder();
  let pcm = vec![0.0; 16_000 * 5];
  let lines = [(0, 2000, 1), (2100, 2450, 2), (2500, 5000, 1)].map(|(start_ms, end_ms, id)| {
    Utterance { start_ms, end_ms, speaker: Some(id), ..Default::default() }
  });
  let turns = [crate::Turn { start_ms: 0, end_ms: 5000, speaker: 42 }];
  assert_eq!(model.speaker_changes(&pcm, &lines, &turns).unwrap(), [Different(Tentative); 2]);
}

#[test]
fn identical_voice_corrects_fragmentation_without_changing_source() {
  use ChangeConfidence::Tentative;
  use SpeakerChange::Same;
  let model = synthetic_embedder();
  let pcm = det_vec(&mut 12345, 16000, 0.5).repeat(3);
  let lines = [0, 1, 2].map(|i| Utterance {
    start_ms: i * 1000,
    end_ms: (i + 1) * 1000,
    speaker: Some(i),
    ..Default::default()
  });
  assert_eq!(model.speaker_changes(&pcm, &lines, &[]).unwrap(), [Same(Tentative); 2]);
  let unknown = lines.map(|mut u| {
    u.speaker = None;
    u
  });
  assert_eq!(
    model.speaker_changes(&vec![0.0; pcm.len()], &unknown, &[]).unwrap(),
    [SpeakerChange::Unknown; 2]
  );
}

#[test]
fn aggregate_reads_each_stage_at_its_own_frame_rate() {
  // Some bands start partway through a four-frame repeat.
  let frames = 148;
  let stem: Vec<_> = (0..frames * 2).map(|n| n as f32).collect();
  let half: Vec<_> = (0..frames).map(|n| n as f32 + 1.0).collect();
  let quarter: Vec<_> = (0..frames / 2).map(|n| n as f32 - 1.0).collect();
  let weights = [1., 2., 3., 4., 5., 6.];
  for parallel in [false, true] {
    let mut out = vec![f32::NAN; frames * 2];
    ops::aggregate_stages(&[&stem, &half, &quarter], &weights, 0, 2, &mut out, parallel);
    let mut part = vec![f32::NAN; 10];
    ops::aggregate_stages(&[&stem, &half, &quarter], &weights, 3, 2, &mut part, parallel);
    assert_eq!(part, out[6..16]);
    for t in 0..frames {
      for c in 0..2 {
        let want = stem[t * 2 + c] * weights[c]
          + half[(t / 2) * 2 + c] * weights[2 + c]
          + quarter[(t / 4) * 2 + c] * weights[4 + c];
        assert_eq!(out[t * 2 + c], want);
      }
    }
  }
}

fn det_resblock(seed: &mut u64, hc: usize) -> ResBlock {
  ResBlock {
    hc,
    dw1: det_vec(seed, 9 * hc, 0.25),
    pw1: det_linear(seed, hc, hc),
    bn1_scale: det_vec(seed, hc, 0.2).into_iter().map(|v| 1.0 + v).collect(),
    bn1_shift: det_vec(seed, hc, 0.1),
    dw2: det_vec(seed, 9 * hc, 0.25),
    pw2: det_linear(seed, hc, hc),
  }
}

#[test]
fn projected_stages_match_unbanded_across_band_boundaries() {
  let mut model = synthetic_embedder();
  let mut seed = 0xbaad_f00d_cafe_babe;
  let stage = &mut model.stages[0];
  stage.hc = 16;
  stage.down_b = det_vec(&mut seed, stage.hc, 0.05);
  stage.kf = 1;
  stage.out_f = stage.in_f;
  let k = stage.kt * stage.in_c;
  stage.down_w =
    pack_down_w(&det_vec(&mut seed, k * stage.hc, 0.15), stage.in_c, stage.hc, stage.kt);
  stage.blocks = (0..3).map(|_| det_resblock(&mut seed, stage.hc)).collect();
  stage.proj = Some(det_linear(&mut seed, stage.hc, stage.in_c));

  assert!(model.activation_len(540, true) < model.activation_len(540, false));

  // 130 output rows leave just two rows after the first band. The second
  // band's overlap also tests padding close to the real end of the clip.
  let mut sc = EmbedScratch::default();
  for frames in [540, 260, 252] {
    let pcm = det_vec(&mut seed, frames * model::HOP_LEN + WIN_LEN, 0.5);
    let expected = model.embed(&pcm).unwrap();
    let streamed = model.embed_clip(&pcm, &mut sc).unwrap();
    assert_eq!(
      streamed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let got = model.embed_with_scratch(&pcm, &mut sc).unwrap();
    assert_eq!(
      got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
  }
}
