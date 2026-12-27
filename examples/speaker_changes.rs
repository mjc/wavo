// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Export adjacent speaker predictions without transcript text or voiceprints.
//!
//! `cargo run --release --example speaker_changes -- REDIMNET.gguf NEMOTRON.gguf AUDIO.wav
//! MOSS.json` reads mono 16 kHz PCM16 and the corresponding MOSS `diarized_json`. Each row in
//! `boundaries` describes one pair of consecutive segments, with times in milliseconds.
//! Compare raw labels with global clustering and local changes on the same candidates.
//! Append `ALIGNER.gguf ASR.gguf LANGUAGE` to also measure recovery and export the
//! resulting change times and overlapping turns. Timings exclude loading models.

use std::collections::HashMap;
use std::error::Error;
use std::time::Instant;

use serde_json::{Value, json};
use wavo::{Diarizer, SpeakerChange, SpeakerEmbedder, Utterance};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn milliseconds(value: &Value) -> Result<u32> {
  let ms = (value.as_f64().ok_or("expected seconds")? * 1000.0).round();
  if !(0.0..=f64::from(u32::MAX)).contains(&ms) {
    return Err("invalid timestamp".into());
  }
  Ok(ms as u32)
}

fn utterances(path: &str) -> Result<Vec<Utterance>> {
  let data: Value = serde_json::from_slice(&std::fs::read(path)?)?;
  let mut ids = HashMap::new();
  let mut lines = Vec::new();
  for segment in data["segments"].as_array().ok_or("missing segments")? {
    let mut u = Utterance::default();
    u.start_ms = milliseconds(&segment["start"])?;
    u.end_ms = milliseconds(&segment["end"])?;
    u.text = segment["text"].as_str().ok_or("missing text")?.to_owned();
    if let Some(id) = segment["speaker"].as_str() {
      let next = u32::try_from(ids.len())?;
      u.speaker = Some(*ids.entry(id).or_insert(next));
    }
    lines.push(u);
  }
  Ok(lines)
}

fn main() -> Result<()> {
  let args: Vec<_> = std::env::args().skip(1).collect();
  let [model, nemotron, audio, transcript, recovery @ ..] = args.as_slice() else {
    return Err("expected REDIMNET.gguf NEMOTRON.gguf AUDIO.wav MOSS.json".into());
  };
  let recovery = match recovery {
    [] => None,
    [aligner, asr, lang] => {
      Some((wavo::Aligner::load_with(aligner, wavo::Backend::Auto)?, wavo::Model::load(asr)?, lang))
    }
    _ => return Err("append ALIGNER.gguf ASR.gguf LANGUAGE for recovery".into()),
  };
  let mut wav = hound::WavReader::open(audio)?;
  let spec = wav.spec();
  if (spec.channels, spec.sample_rate, spec.bits_per_sample, spec.sample_format)
    != (1, 16000, 16, hound::SampleFormat::Int)
  {
    return Err("expected mono 16 kHz PCM16".into());
  }
  let pcm = wav
    .samples::<i16>()
    .map(|s| s.map(|v| f32::from(v) / 32768.0))
    .collect::<std::result::Result<Vec<_>, _>>()?;
  let lines = utterances(transcript)?;
  let embedder = SpeakerEmbedder::load(model)?;
  let diarizer = Diarizer::load(nemotron)?;
  let t = Instant::now();
  let turns = diarizer.diarize(&pcm)?;
  let diarize_ms = t.elapsed().as_millis();
  let t = Instant::now();
  let changes = embedder.speaker_changes(&pcm, &lines, &turns)?;
  let score_ms = t.elapsed().as_millis();
  let mut global = lines.clone();
  let (before, after) = embedder.relink_slice(&pcm, &mut global, &mut [])?;
  let boundaries: Vec<_> = changes.iter().enumerate().map(|(i, change)| {
    let (different, confidence) = match change {
      SpeakerChange::Same(c) => (Some(false), Some(format!("{c:?}"))),
      SpeakerChange::Different(c) => (Some(true), Some(format!("{c:?}"))),
      _ => (None, None),
    };
    let pair = |rows: &[Utterance]| [rows[i].speaker, rows[i+1].speaker];
    json!({"at_ms":lines[i+1].start_ms,"raw":pair(&lines),"global":pair(&global),"different":different,"confidence":confidence})
  }).collect();
  let mut result = json!({"boundaries":boundaries,"speakers":before,"clusters":after,"diarize_ms":diarize_ms,"score_ms":score_ms,"device":diarizer.device().to_string()});
  if let Some((aligner, asr, language)) = recovery {
    let start = Instant::now();
    let recovered =
      embedder.recover_speaker_changes(&pcm, &lines, &turns, &aligner, &asr, language)?;
    let elapsed = start.elapsed().as_millis();
    let changes: Vec<_> = recovered
      .utterances
      .iter()
      .skip(1)
      .zip(&recovered.changes)
      .filter_map(|(u, c)| matches!(c, SpeakerChange::Different(_)).then_some(u.start_ms))
      .collect();
    let overlaps: Vec<_> = recovered.interruptions.iter().map(|t| [t.start_ms, t.end_ms]).collect();
    result["recovery"] = json!({"elapsed_ms":elapsed,"changes_ms":changes,"interruptions_ms":overlaps,
       "utterances":recovered.utterances.len(),"aligner_device":aligner.device().to_string(),"asr_device":asr.device().to_string()});
  }
  println!("{result}");
  Ok(())
}
