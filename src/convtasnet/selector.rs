// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Offline replay for scripts/target-transcript-eval.py. The extractor has already
//! identified a target. Check whether the proposed words fit that voice better
//! than the competing voice before replacing the mixed transcript.

use crate::Transcript;
use crate::parakeet::Parakeet;

#[derive(Debug, PartialEq)]
enum Choice {
  Mix,
  Separated,
}

struct Decision {
  choice: Choice,
  reason: &'static str,
  margin: Option<f64>,
}

impl Decision {
  fn keep(reason: &'static str) -> Self {
    Self { choice: Choice::Mix, reason, margin: None }
  }

  // Each delta compares the same two hypotheses on one stem. Subtracting
  // cancels a preference for either hypothesis shared by both stems.
  fn compare(target_delta: f64, other_delta: f64) -> Self {
    let margin = target_delta - other_delta;
    if !margin.is_finite() {
      return Self::keep("invalid_scores");
    }
    let (choice, reason) = if margin > 0.0 {
      (Choice::Separated, "target_support")
    } else {
      (Choice::Mix, "insufficient_target_support")
    };
    Self { choice, reason, margin: Some(margin) }
  }
}

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
  text.split(|c: char| !c.is_alphanumeric()).filter(|s| !s.is_empty()).map(str::to_lowercase)
}

fn select(
  model: &Parakeet,
  mixed: &Transcript,
  separated: &Transcript,
  target: Option<&(Vec<f32>, usize)>,
  other: &[f32],
) -> crate::Result<Decision> {
  if words(&mixed.text).eq(words(&separated.text)) {
    return Ok(Decision::keep("same_words"));
  }
  let Some((te, tw)) = target else {
    return Ok(Decision::keep("no_encoder_frames"));
  };
  let Some((oe, ow)) = model.encode(other)? else {
    return Ok(Decision::keep("no_encoder_frames"));
  };
  if *tw == 0 || ow == 0 || te.is_empty() || te.len() / tw != oe.len() / ow {
    return Ok(Decision::keep("invalid_frames"));
  }
  let delta = |enc: &[f32], width| {
    model.score_encoded(enc, width, &separated.tokens)
      - model.score_encoded(enc, width, &mixed.tokens)
  };
  Ok(Decision::compare(delta(te, *tw), delta(&oe, ow)))
}

#[test]
fn prefer_words_supported_more_by_the_target() {
  let decision = Decision::compare(4.0, -2.0);
  assert_eq!(decision.choice, Choice::Separated);
  assert_eq!(decision.margin, Decision::compare(9.0, 3.0).margin);
  assert_eq!(Decision::compare(4.0, 5.0).choice, Choice::Mix);
  assert_eq!(Decision::compare(1.0, 1.0).choice, Choice::Mix);
  assert_eq!(Decision::compare(f64::INFINITY, -1.0).choice, Choice::Mix);
  assert_eq!(Decision::compare(f64::NAN, 0.0).choice, Choice::Mix);
  assert!(words("Uh-huh.").eq(words("uh huh")));
  assert!(!words("hello").eq(words("")));
}

fn env_required(name: &str) -> String {
  std::env::var(name).unwrap_or_else(|_| panic!("missing required env var {name}"))
}

fn load_wav_16k_mono_pcm16(path: &str) -> Vec<f32> {
  let mut reader =
    hound::WavReader::open(path).unwrap_or_else(|e| panic!("failed to open wav {path}: {e}"));
  let spec = reader.spec();
  assert_eq!(spec.sample_rate, 16_000, "{path}: expected 16000 Hz, got {}", spec.sample_rate);
  assert_eq!(spec.channels, 1, "{path}: expected mono, got {} channels", spec.channels);
  assert_eq!(
    spec.bits_per_sample, 16,
    "{path}: expected 16-bit PCM, got {} bits",
    spec.bits_per_sample
  );
  assert_eq!(
    spec.sample_format,
    hound::SampleFormat::Int,
    "{path}: expected integer PCM wav, got {:?}",
    spec.sample_format
  );
  reader
    .samples::<i16>()
    .map(|s| {
      s.unwrap_or_else(|e| panic!("failed to decode sample in {path}: {e}")) as f32 / 32768.0
    })
    .collect()
}

#[test]
#[ignore]
fn target_transcript_replay() {
  use std::io::{BufWriter, Write};
  use std::path::Path;
  use std::time::Instant;

  use serde_json::{Value, json};

  use crate::{Backend, Model, SpeakerEmbedder, TargetSpeakerExtractor, Turn};

  let cases_path = env_required("WAVO_TARGET_CASES");
  let output_path = env_required("WAVO_TARGET_OUTPUT");
  let sep_path = env_required("WAVO_TARGET_SEPARATOR");
  let emb_path = env_required("WAVO_TARGET_EMBEDDER");
  let asr_path = env_required("WAVO_TARGET_ASR");
  let t_load = Instant::now();
  let extractor = TargetSpeakerExtractor::load(&sep_path)
    .unwrap_or_else(|e| panic!("failed to load separator {sep_path}: {e}"));
  let embedder = SpeakerEmbedder::load(&emb_path)
    .unwrap_or_else(|e| panic!("failed to load embedder {emb_path}: {e}"));
  let model = Model::load_with(&asr_path, Backend::Gpu)
    .unwrap_or_else(|e| panic!("failed to load ASR model {asr_path}: {e}"));
  let crate::Family::Parakeet(parakeet) = &model.family else {
    panic!("WAVO_TARGET_ASR must be a Parakeet TDT model");
  };
  let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
  eprintln!("gpu={} model_load_ms={load_ms:.1}", model.device());

  let raw_cases = std::fs::read(&cases_path)
    .unwrap_or_else(|e| panic!("failed to read WAVO_TARGET_CASES {cases_path}: {e}"));
  let rows: Value = serde_json::from_slice(&raw_cases)
    .unwrap_or_else(|e| panic!("invalid JSON in {cases_path}: {e}"));
  let rows = rows.as_array().expect("WAVO_TARGET_CASES must be a JSON array");

  let out_file = Path::new(&output_path);
  if let Some(parent) = out_file.parent()
    && !parent.as_os_str().is_empty()
  {
    std::fs::create_dir_all(parent)
      .unwrap_or_else(|e| panic!("failed to create output dir {}: {e}", parent.display()));
  }
  let mut writer = BufWriter::new(
    std::fs::File::create(out_file)
      .unwrap_or_else(|e| panic!("failed to create WAVO_TARGET_OUTPUT {output_path}: {e}")),
  );

  for row in rows {
    let group = row["group"].as_str().expect("row.group must be a string");
    let key = row["k"].as_str().expect("row.k must be a string");
    let wav_path = row["path"].as_str().expect("row.path must be a string");
    assert_ne!(group, "mix", "WAVO_TARGET_CASES must contain AMI wav rows only, got group=mix");
    let pcm = load_wav_16k_mono_pcm16(wav_path);
    let turns: Vec<Turn> = row["turns"]
      .as_array()
      .expect("row.turns must be an array")
      .iter()
      .map(|t| {
        let arr = t.as_array().expect("turn must be [start_ms, end_ms, speaker]");
        assert_eq!(arr.len(), 3, "turn must have 3 elements");
        Turn {
          start_ms: arr[0].as_u64().expect("turn start_ms") as u32,
          end_ms: arr[1].as_u64().expect("turn end_ms") as u32,
          speaker: arr[2].as_u64().expect("turn speaker") as u32,
        }
      })
      .collect();

    for case in row["cases"].as_array().expect("row.cases must be an array") {
      assert_eq!(case[1], "", "reference text must be stripped before replay");
      assert_eq!(case[2], "", "competing text must be stripped before replay");
      let idx = case[0].as_u64().expect("case[0] must be turn index") as usize;
      let turn = *turns.get(idx).unwrap_or_else(|| panic!("{key}: turn index {idx} out of range"));
      let start = turn.start_ms as usize * 16;
      let end = turn.end_ms as usize * 16;
      assert!(end <= pcm.len(), "{key}: turn {idx} ({start}..{end}) exceeds pcm {}", pcm.len());
      let dur_ms = turn.end_ms - turn.start_ms;
      let mix_pcm = &pcm[start..end];

      let t_ext = Instant::now();
      let ext = extractor
        .extract_with(&embedder, &pcm, &turns, turn, |voice, other| {
          (voice.to_vec(), other.to_vec())
        })
        .unwrap_or_else(|e| panic!("{key} turn {idx}: extractor failed: {e}"));
      let extract_ms = t_ext.elapsed().as_secs_f64() * 1000.0;

      let t_mix = Instant::now();
      let mix_tx = parakeet.transcribe(mix_pcm, None).expect("mixed decode failed");
      let mix_ms = t_mix.elapsed().as_secs_f64() * 1000.0;
      let accepted = ext.is_some();
      let (sep_text, decision, separated_ms, score_ms) = if let Some((target, other)) = ext {
        assert_eq!(target.len(), mix_pcm.len());
        assert_eq!(other.len(), mix_pcm.len());
        assert!(target.iter().chain(&other).all(|v| v.is_finite()));
        let t_sep = Instant::now();
        let enc = parakeet.encode(&target).expect("target encode failed");
        let sep_tx = enc
          .as_ref()
          .map_or_else(Transcript::default, |(e, w)| parakeet.transcribe_encoded(e, *w, None));
        let sep_ms = t_sep.elapsed().as_secs_f64() * 1000.0;
        let t_score = Instant::now();
        let choice =
          select(parakeet, &mix_tx, &sep_tx, enc.as_ref(), &other).expect("scoring failed");
        let ms =
          if choice.margin.is_some() { t_score.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        (sep_tx.text, choice, sep_ms, ms)
      } else {
        (mix_tx.text.clone(), Decision::keep("extractor_abstained"), 0.0, 0.0)
      };
      let (choice, selected) = match decision.choice {
        Choice::Mix => ("mix", &mix_tx.text),
        Choice::Separated => ("separated", &sep_text),
      };
      let obj = json!({
        "g": group,
        "k": key,
        "i": idx,
        "dur": dur_ms,
        "accepted": accepted,
        "mix": mix_tx.text,
        "separated": sep_text,
        "selected": selected,
        "choice": choice,
        "reason": decision.reason,
        "extract_ms": extract_ms,
        "mix_ms": mix_ms,
        "separated_ms": separated_ms,
        "score_ms": score_ms,
        "scores": {"sep_specificity": decision.margin},
      });
      writeln!(writer, "{obj}").unwrap_or_else(|e| panic!("failed writing {output_path}: {e}"));
    }
  }
  writer.flush().unwrap_or_else(|e| panic!("failed flushing {output_path}: {e}"));
}
