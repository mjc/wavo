// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::*;

fn config(layers: usize, shared: usize) -> Config {
  Config {
    layers,
    d: 64,
    d_ff: 128,
    ffn: vec![128; layers],
    heads: 4,
    kv_heads: 1,
    hd_swa: 16,
    hd_full: 32,
    rope_theta_swa: 10_000.0,
    rope_theta_full: 1_000_000.0,
    sliding_window: 8,
    sliding: (0..layers).map(|i| i % 5 != 4).collect(),
    shared_kv_layers: shared,
    ple_dim: 8,
    rms_eps: 1e-6,
    softcap: 30.0,
    vocab: 128,
    max_pos: 64,
    bos: 2,
    eos: 1,
    turn_start: 3,
    turn_end: 4,
  }
}

#[test]
fn lane_stops_restore_caller_order() {
  // Three lanes in an order unlike the caller's: one stops on a token, one at its cap, one at
  // its cap later.
  let mut runs =
    vec![LaneRun::new(2, &[7], 4, 32), LaneRun::new(0, &[7], 1, 32), LaneRun::new(1, &[7], 9, 4)];
  assert!(runs.iter().all(|r| r.pos == 0 && !r.done));
  assert_eq!(runs[2].limit, 3); // the columns leave three slots
  let alive: Vec<bool> = runs.iter_mut().map(|r| r.advance(5, &|t| t == 99, 32)).collect();
  assert_eq!(alive, vec![true, false, true]);
  assert_eq!(runs[1].out, vec![5]); // the cap stops it after one token
  assert!(!runs[0].advance(99, &|t| t == 99, 32));
  assert!(runs[2].advance(6, &|t| t == 99, 32));
  assert_eq!(runs[0].out, vec![5]); // the stop token is not emitted
  assert_eq!(runs[0].pos, 1); // advanced once, then frozen
  assert!(!runs[2].advance(7, &|t| t == 99, 32));
  assert_eq!(runs[2].out, vec![5, 6, 7]);
  assert_eq!(runs[2].pos, 2);

  // A lane at its last column stops without writing past it.
  let mut edge = LaneRun::new(3, &[7], 99, 2);
  edge.limit = 99;
  assert!(edge.advance(8, &|t| t == 99, 2));
  assert!(!edge.advance(9, &|t| t == 99, 2));
  assert_eq!(edge.out, vec![8]);

  let out: Vec<Vec<u32>> = runs.into_iter().fold(vec![Vec::<u32>::new(); 3], |mut o, r| {
    o[r.item] = r.out;
    o
  });
  assert_eq!(out, vec![vec![5], vec![5, 6, 7], vec![5]]);
}

#[test]
fn lane_advance_trims_and_stops_on_repeat_loop() {
  let pattern = [10u32, 11, 12, 13];
  let seq: Vec<u32> = pattern.into_iter().cycle().take(16).collect();
  let mut run = LaneRun::new(0, &[7], 32, 64);
  for &t in &seq[..15] {
    assert!(run.advance(t, &|id| id == 99, 64));
  }
  assert_eq!(run.pos, 15);
  assert_eq!(run.cur, 12);
  assert!(!run.advance(seq[15], &|id| id == 99, 64));
  assert!(run.done);
  assert_eq!(run.out, pattern);
  assert_eq!(run.pos, 15);
  assert_eq!(run.cur, 12);

  // Leading text stays while the repeated tail is trimmed, even at the exact cap.
  let mut run = LaneRun::new(0, &[7], 18, 64);
  run.out = vec![1, 2];
  for &t in &seq[..15] {
    assert!(run.advance(t, &|id| id == 99, 64));
  }
  assert!(!run.advance(seq[15], &|id| id == 99, 64));
  assert!(run.done);
  assert_eq!(run.out, vec![1, 2, 10, 11, 12, 13]);

  // A stop token stops without appending or trimming.
  let mut run = LaneRun::new(0, &[7], 32, 64);
  run.out = seq[..15].to_vec();
  assert!(!run.advance(99, &|id| id == 99, 64));
  assert!(run.done);
  assert_eq!(run.out, seq[..15]);
}

#[test]
fn lane_advance_preserves_normal_text_and_short_repeats() {
  let mut run = LaneRun::new(0, &[7], 64, 128);
  for t in 10u32..50 {
    assert!(run.advance(t, &|id| id == 99, 128));
  }
  assert!(!run.done);
  assert_eq!(run.out, (10u32..50).collect::<Vec<_>>());
  assert_eq!(run.pos, 40);
  assert_eq!(run.cur, 49);

  // Three repeats of a 4-token span do not trigger the 4-repeat guard.
  let mut run = LaneRun::new(0, &[7], 32, 64);
  let three: Vec<u32> = [10u32, 11, 12, 13].into_iter().cycle().take(12).collect();
  for &t in &three {
    assert!(run.advance(t, &|id| id == 99, 64));
  }
  assert!(!run.done);
  assert_eq!(run.out, three);

  // A 3-token repeat stays below the minimum period of 4.
  let mut run = LaneRun::new(0, &[7], 32, 64);
  let short: Vec<u32> = [10u32, 11, 12].into_iter().cycle().take(12).collect();
  for &t in &short {
    assert!(run.advance(t, &|id| id == 99, 64));
  }
  assert!(!run.done);
  assert_eq!(run.out, short);
}

#[test]
fn config_validation_rejects_bad_geometry() {
  assert!(config(10, 5).validate().is_ok());
  let mut c = config(10, 4);
  c.heads = 3;
  c.kv_heads = 2;
  assert!(c.validate().is_err());
  let mut c = config(10, 10);
  c.shared_kv_layers = 10;
  assert!(c.validate().is_err());
  let mut c = config(10, 0);
  c.sliding.clear();
  assert!(c.validate().is_err());
  // The GPU attention kernel takes heads up to MAX_HEAD: reject wider ones instead of
  // panicking there.
  let mut c = config(10, 0);
  c.hd_full = MAX_HEAD;
  assert!(c.validate().is_ok());
  c.hd_full = MAX_HEAD + 2;
  let err = c.validate().unwrap_err();
  assert!(err.to_string().contains("max 512"), "{err}");
  let mut c = config(10, 0);
  c.hd_swa = MAX_HEAD + 2;
  let err = c.validate().unwrap_err();
  assert!(err.to_string().contains("key_length_swa"), "{err}");
}

#[test]
fn schedule_fill_refills_freed_slots_longest_first() {
  let prompts_v: Vec<Vec<u32>> =
    vec![vec![1; 10], vec![1; 40], vec![1; 20], vec![1; 40], vec![1; 5]];
  let prompts: Vec<&[u32]> = prompts_v.iter().map(|p| p.as_slice()).collect();
  let caps = vec![4usize; prompts.len()];
  let cols = 64;
  let order = crate::lanes::sort_lpt(prompts.len(), |i| prompts[i].len());
  assert_eq!(order, vec![1, 3, 2, 0, 4]);
  let mut sched = LaneScheduler::<LaneRun>::new(2, order);

  assert_eq!(schedule_fill(&mut sched, &prompts, &caps, cols), vec![0, 1]);
  assert_eq!(sched.get(0).unwrap().item, 1);
  assert_eq!(sched.get(1).unwrap().item, 3);

  // The shorter cue finishes: its slot takes the next prompt, the long cue keeps its lane.
  sched.take(0);
  assert_eq!(schedule_fill(&mut sched, &prompts, &caps, cols), vec![0]);
  assert_eq!(sched.get(0).unwrap().item, 2);
  assert_eq!(sched.get(1).unwrap().item, 3);

  sched.take(0);
  assert_eq!(schedule_fill(&mut sched, &prompts, &caps, cols), vec![0]);
  assert_eq!(sched.get(0).unwrap().item, 0);
  sched.take(0);
  assert_eq!(schedule_fill(&mut sched, &prompts, &caps, cols), vec![0]);
  assert_eq!(sched.get(0).unwrap().item, 4);

  // Nothing is left: an empty slot stays empty.
  sched.take(0);
  assert!(schedule_fill(&mut sched, &prompts, &caps, cols).is_empty());
  assert!(sched.get(0).is_none());
}

#[test]
fn copy_kv_prefix_copies_between_lanes_without_self_aliasing_gpu() {
  let Ok(gpu) = Gpu::new(true, None) else { return };
  let (lanes, cols, prefix, width) = (3usize, 6usize, 4usize, 8usize);
  let mut data = vec![0.0f32; lanes * cols * width];
  for r in 0..prefix {
    for c in 0..width {
      data[r * width + c] = (r * 100 + c + 1) as f32;
    }
  }
  let kv = gpu.buffer(lanes * cols * width);
  gpu.write(&kv, &data);
  let tmp = gpu.buffer(prefix * width);
  let read = gpu.readback(lanes * cols * width);
  let mut groups = Groups::new();
  let got = gpu
    .run(&mut groups, &kv, &read, lanes * cols * width, |pass| {
      copy_kv_prefix(pass, &kv, &tmp, KvCopySpec { src: 0, filled: &[0, 2], cols, prefix, width });
    })
    .unwrap();
  let src_slice = &data[..prefix * width];
  // Lane 0 keeps its prefix, lane 1 stays zero, lane 2 gets lane 0's prefix.
  assert_eq!(&got[..prefix * width], src_slice);
  assert_eq!(&got[cols * width..(cols + prefix) * width], &vec![0.0f32; prefix * width][..]);
  assert_eq!(&got[2 * cols * width..(2 * cols + prefix) * width], src_slice);
}

#[test]
fn shared_kv_reads_the_last_own_layer_of_each_kind() {
  // Pattern 4 sliding then 1 full: layers 0..14 own K/V (last sliding 13, last full 14).
  let c = config(35, 20);
  for i in 15..35 {
    let want = if c.sliding[i] { 13 } else { 14 };
    assert_eq!(c.kv_source(i), want, "layer {i}");
    assert!(c.is_shared(i));
  }
  assert_eq!(c.kv_source(13), 13);
  assert_eq!(c.kv_source(14), 14);
  assert!(!c.is_shared(12));
}

#[test]
fn softcap_is_symmetric_and_bounded() {
  assert_eq!(softcap(0.0, 30.0), 0.0);
  assert!((softcap(30.0, 30.0) - 30.0 * 1.0f32.tanh()).abs() < 1e-6);
  assert!(softcap(1.0e9, 30.0) <= 30.0);
  assert!(softcap(-1.0e9, 30.0) >= -30.0);
  assert_eq!(softcap(2.5, 0.0), 2.5);
}

#[test]
fn proportional_rope_zeroes_the_unrotated_pairs() {
  let c = config(5, 0);
  let factors: Vec<f32> = (0..16).map(|j| if j < 8 { 1.0 } else { 1e30 }).collect();
  let table = c.rope_table(1_000_000.0, 32, 2, Some(factors.as_slice()));
  let row = &table[32..64];
  for j in 8..16 {
    assert!((row[j] - 1.0).abs() < 1e-6, "cos {j}");
    assert!(row[16 + j].abs() < 1e-6, "sin {j}");
  }
  // The rotated pairs match the plain formula.
  let plain = c.rope_table(1_000_000.0, 32, 2, None);
  for j in 0..8 {
    assert!((row[j] - plain[32 + j]).abs() < 1e-6);
  }
}

#[test]
fn prompt_has_the_subtitle_blocks_and_template() {
  let s = system_prompt(Some("en"), "ru", &[]);
  assert!(s.starts_with("TASK: Translate English subtitles into Russian."));
  assert!(s.contains("CURRENT_SOURCE"));
  assert!(s.contains("no labels or commentary") || s.contains("without labels or commentary"));
  assert_eq!(user_prompt("Hi", None), "[CURRENT_SOURCE]\nHi");
  assert_eq!(
    user_prompt("Hi", Some(" Previous line ")),
    "[PREVIOUS_SOURCE]\nPrevious line\n\n[CURRENT_SOURCE]\nHi"
  );
  let p = format_prompt("Hi", Some("en"), "ru", None, &[("cat".into(), "кот".into())]);
  let super::FormattedPrompt::SystemUser { system: sys, user } = p else {
    panic!("a chat turn has a system and a user message");
  };
  assert!(sys.contains("Terminology: cat=кот."));
  assert_eq!(user, "[CURRENT_SOURCE]\nHi");
}

#[test]
fn layer_kv_slots_index_dense_cache() {
  let c = config(35, 20);
  let own = c.own_kv_layers();
  assert_eq!(own, 15);
  let layers: Vec<LayerKv<(), ()>> = (0..c.layers)
    .map(|i| {
      if c.is_shared(i) {
        LayerKv::Shared { slot: c.kv_source(i) }
      } else {
        LayerKv::Own { slot: i, k: (), v: (), k_norm: () }
      }
    })
    .collect();
  let cache: Vec<KvCache<bool>> = (0..own).map(|i| KvCache { k: c.sliding[i], v: false }).collect();
  for (i, layer) in layers.iter().enumerate() {
    let slot = layer.slot();
    assert!(slot < own, "layer {i} slot {slot}");
    assert_eq!(cache[slot].k, c.sliding[i], "layer {i} head kind");
    if i < own {
      assert!(matches!(layer, LayerKv::Own { slot: s, .. } if *s == i));
    } else {
      let want = if c.sliding[i] { 13 } else { 14 };
      assert!(matches!(layer, LayerKv::Shared { slot: s } if *s == want));
    }
  }
}

#[test]
fn decode_piece_table_handles_text_bytes_and_specials() {
  assert_eq!(decode_piece("▁hello", 1), DecodePiece::Text(" hello".into()));
  assert_eq!(decode_piece("a▁b", 1), DecodePiece::Text("a b".into()));
  assert_eq!(decode_piece("plain", 1), DecodePiece::Text("plain".into()));
  assert_eq!(decode_piece("<0x0A>", 6), DecodePiece::Byte(0x0A));
  assert_eq!(decode_piece("<0xbf>", 6), DecodePiece::Byte(0xBF));
  assert_eq!(decode_piece("<0xGG>", 6), DecodePiece::Text("<0xGG>".into()));
  assert_eq!(decode_piece("<0x1>", 6), DecodePiece::Text("<0x1>".into()));
  assert_eq!(decode_piece("<0x123>", 6), DecodePiece::Text("<0x123>".into()));
  assert_eq!(decode_piece("<bos>", 3), DecodePiece::Ignore);
  assert_eq!(decode_piece("<|turn>", 4), DecodePiece::Ignore);
  assert_eq!(decode_piece("<0x0A>", 3), DecodePiece::Ignore);

  let tok = Tokenizer {
    ids: std::collections::HashMap::new(),
    merges: std::collections::HashMap::new(),
    byte_ids: [None; 256],
    decode: vec![
      decode_piece("<bos>", 3),
      decode_piece("▁hi", 1),
      decode_piece("▁", 1),
      decode_piece("<0xD0>", 6),
      decode_piece("<0xBF>", 6),
      decode_piece("<0x0A>", 4),
    ],
  };
  assert_eq!(tok.decode(&[0, 1, 2, 3, 4, 5, 99]), " hi п");
}
