// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Compare ASR on mixed and isolated audio for the same interruption windows.
//!
//! `cargo run --release --example target_speaker -- CONVTASNET.gguf REDIMNET.gguf
//! NEMOTRON.gguf ASR.gguf AUDIO.wav REPORT.json`
//!
//! Use the JSON from the `speaker_changes` example with recovery enabled and the same
//! audio and diarizer. Output contains transcript text. A null estimate means the
//! extractor abstained. Extraction time excludes loading, diarization and ASR.

use std::error::Error;
use std::time::Instant;

use serde_json::{Value, json};
use wavo::{Diarizer, Model, SpeakerEmbedder, TargetSpeakerExtractor};

fn main() -> Result<(), Box<dyn Error>> {
  let args: Vec<_> = std::env::args().skip(1).collect();
  let [separator, embedder, diarizer, asr, audio, report] = args.as_slice() else {
    return Err(
      "expected CONVTASNET.gguf REDIMNET.gguf NEMOTRON.gguf ASR.gguf AUDIO.wav REPORT.json".into(),
    );
  };
  let report: Value = serde_json::from_slice(&std::fs::read(report)?)?;
  let candidates: Vec<[u32; 2]> =
    serde_json::from_value(report["recovery"]["interruptions_ms"].clone())?;
  let mut wav = hound::WavReader::open(audio)?;
  let spec = wav.spec();
  if (spec.channels, spec.sample_rate, spec.bits_per_sample, spec.sample_format)
    != (1, 16000, 16, hound::SampleFormat::Int)
  {
    return Err("expected mono 16 kHz PCM16".into());
  }
  let pcm = wav
    .samples::<i16>()
    .map(|s| s.map(|v| f32::from(v) / 32768.))
    .collect::<Result<Vec<_>, _>>()?;
  let turns = Diarizer::load(diarizer)?.diarize(&pcm)?;
  let extractor = TargetSpeakerExtractor::load(separator)?;
  let voices = SpeakerEmbedder::load(embedder)?;
  let model = Model::load(asr)?;
  for [start, end] in candidates {
    let mut matching = turns.iter().filter(|t| t.start_ms == start && t.end_ms == end);
    let (Some(&target), None) = (matching.next(), matching.next()) else {
      return Err(format!("no unique diarizer turn for {start}..{end} ms").into());
    };
    let now = Instant::now();
    let output = extractor.extract(&voices, &pcm, &turns, target)?;
    let ms = now.elapsed().as_secs_f64() * 1000.;
    let raw = model.transcribe(&pcm[start as usize * 16..end as usize * 16])?.text;
    let estimate = output.map(|v| model.transcribe(&v).map(|t| t.text)).transpose()?;
    println!(
      "{}",
      json!({"start_ms":start,"end_ms":end,"speaker":target.speaker,
      "extract_ms":ms,"mixed":raw,"estimate":estimate})
    );
  }
  Ok(())
}
