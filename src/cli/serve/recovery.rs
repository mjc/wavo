// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Optional second pass on the same mono PCM that MOSS heard.

use std::collections::HashMap;
use std::io::Read;
use std::sync::Arc;

use wavo::{Transcript, Turn, Utterance};

use super::Server;
use super::options::SecondPass;
use super::slots::Loaded;
use super::transcribe::transcribe_error;
use crate::audio::TempSpool;
use crate::http::{Fail, Res, fail};
use crate::output::Overlap;

const WINDOW: usize = 300 * 16_000;

fn spool_error(e: anyhow::Error) -> Fail {
  fail(500, format!("saving speaker recovery audio: {e:#}"))
}

pub(super) fn record(spool: &mut Option<TempSpool>, samples: &[f32]) -> Res<()> {
  let spool = match spool {
    Some(s) => s,
    None => spool.insert(TempSpool::create("recovery").map_err(spool_error)?),
  };
  spool.write_all(bytemuck::cast_slice(samples)).map_err(spool_error)
}

struct Recovery {
  diarizer: Arc<wavo::Diarizer>,
  voices: Arc<wavo::SpeakerEmbedder>,
  aligner: Arc<wavo::Aligner>,
  retry: Arc<Loaded>,
  extractor: wavo::TargetSpeakerExtractor,
}

impl Server {
  pub(super) fn recover_recording(
    &self,
    pass: SecondPass,
    spool: Option<TempSpool>,
    total: usize,
    transcript: &mut Transcript,
  ) -> Res<Option<Overlap>> {
    if total == 0 {
      return Ok(match pass {
        SecondPass::Recover => None,
        SecondPass::Candidates(model) => Some(Overlap { model, rows: vec![] }),
      });
    }
    let spool = spool
      .ok_or_else(|| fail(400, format!("send {} before file for streaming audio", pass.field())))?;
    self.second_pass(pass, spool.rewind().map_err(spool_error)?, total, transcript)
  }

  pub(super) fn second_pass(
    &self,
    pass: SecondPass,
    mut audio: impl Read,
    total: usize,
    transcript: &mut Transcript,
  ) -> Res<Option<Overlap>> {
    let SecondPass::Candidates(model) = pass else {
      self.recover(audio, total, transcript)?;
      return Ok(None);
    };
    let path = model.cached_path();
    if !path.is_file() {
      return Err(fail(
        503,
        format!(
          "overlap_model={} requires its converted Q8_0 weights in the server cache",
          model.name()
        ),
      ));
    }
    let diarizer = self.speakers()?;
    let backend = self.backend;
    let mut rows = Vec::new();
    let mut decoder = None;
    for start in (0..total).step_by(WINDOW) {
      let mut pcm = vec![0f32; WINDOW.min(total - start)];
      audio.read_exact(bytemuck::cast_slice_mut(&mut pcm)).map_err(|e| spool_error(e.into()))?;
      let diarizer = diarizer.clone();
      let path = path.clone();
      // Keep the weights only for this request. Load and decode in the same lane as ASR.
      let (loaded, mut candidates) = self.batch.run_exclusive_value(pcm.len(), move || {
        let loaded = match decoder {
          Some(d) => d,
          None => wavo::overlap::Decoder::load(model, &path, backend).map_err(transcribe_error)?,
        };
        let candidates = loaded.candidates(&diarizer, &pcm).map_err(transcribe_error)?;
        Ok((loaded, candidates))
      })?;
      decoder = Some(loaded);
      let base = (start / 16) as u32;
      for row in &mut candidates {
        row.start_ms += base;
        row.end_ms += base;
      }
      rows.extend(candidates);
    }
    Ok(Some(Overlap { model, rows }))
  }

  fn recover(&self, mut audio: impl Read, total: usize, transcript: &mut Transcript) -> Res<()> {
    let path = std::env::var_os("WAVO_TARGET_SEPARATOR")
      .ok_or_else(|| fail(503, "speaker_recovery requires WAVO_TARGET_SEPARATOR on the server"))?;
    let recovery = Arc::new(Recovery {
      aligner: self.aligner()?,
      diarizer: self.speakers()?,
      voices: self.clusterer()?,
      retry: self.select("parakeet-v3", Some("en"), false)?,
      extractor: wavo::TargetSpeakerExtractor::load(path).map_err(transcribe_error)?,
    });
    let before = transcript.utterances.len();
    let mut out = Vec::with_capacity(before);
    let mut remaining = transcript.utterances.as_slice();
    for start in (0..total).step_by(WINDOW) {
      let mut pcm = vec![0f32; WINDOW.min(total - start)];
      audio.read_exact(bytemuck::cast_slice_mut(&mut pcm)).map_err(|e| spool_error(e.into()))?;
      let base = (start / 16) as u32;
      let end = base + (pcm.len() / 16) as u32;
      let count = remaining.partition_point(|u| u.start_ms < end);
      let (block, rest) = remaining.split_at(count);
      remaining = rest;
      // Never truncate a line or retry a gap across a window edge.
      let n =
        block.iter().position(|u| u.end_ms > end || u.start_ms >= u.end_ms).unwrap_or(block.len());
      if n > 0 {
        let mut lines = block[..n].to_vec();
        for u in &mut lines {
          u.start_ms -= base;
          u.end_ms -= base;
        }
        let pass = recovery.clone();
        let rows = self.batch.run_exclusive_value(pcm.len(), move || pass.window(&pcm, &lines))?;
        for mut u in rows {
          u.start_ms += base;
          u.end_ms += base;
          out.push(u);
        }
      }
      out.extend_from_slice(&block[n..]);
    }
    out.extend_from_slice(remaining);
    eprintln!("speaker recovery: {before} -> {} segments", out.len());
    if out.len() != before {
      transcript.text = out.iter().map(|u| u.text.as_str()).collect::<Vec<_>>().join(" ");
      transcript.utterances = out;
    }
    Ok(())
  }
}

impl Recovery {
  fn window(&self, pcm: &[f32], lines: &[Utterance]) -> Res<Vec<Utterance>> {
    let mut turns = self.diarizer.diarize(pcm).map_err(transcribe_error)?;
    // The diarizer rounds the last frame to a frame boundary.
    for t in &mut turns {
      t.end_ms = t.end_ms.min((pcm.len() / 16) as u32);
    }
    turns.retain(|t| t.start_ms < t.end_ms);
    let recovered = self
      .voices
      .recover_speaker_changes(pcm, lines, &turns, &self.aligner, &self.retry.model, "en")
      .map_err(transcribe_error)?;
    let mut rows = recovered.utterances;
    let labels = speaker_labels(lines, &turns);
    for row in &mut rows {
      if row.speaker.is_none() && row.tokens.is_empty() {
        row.speaker = dominant(row, &turns).and_then(|s| labels.get(&s).copied());
      }
    }
    let mut added = 0;
    for target in &recovered.interruptions {
      let speaker = labels.get(&target.speaker).copied();
      if speaker.is_some_and(|id| already_speaking(id, target, &rows)) {
        continue;
      }
      let Some(voice) =
        self.extractor.extract(&self.voices, pcm, &turns, *target).map_err(transcribe_error)?
      else {
        continue;
      };
      let text = self.retry.model.transcribe(&voice).map_err(transcribe_error)?.text;
      if !novel(&text, target, &rows) {
        continue;
      }
      let mut row = Utterance::default();
      row.start_ms = target.start_ms;
      row.end_ms = target.end_ms;
      row.speaker = speaker;
      row.text = text;
      rows.push(row);
      added += 1;
    }
    if added > 0 {
      rows.sort_by_key(|u| u.start_ms);
    }
    eprintln!(
      "speaker recovery: {} turns, {} overlap candidates, {added} replies",
      turns.len(),
      recovered.interruptions.len()
    );
    Ok(rows)
  }
}

// Diarizer IDs are local to this window. Learn correspondences only from unambiguous
// native lines. Leave the existing unknown label when the evidence disagrees.
fn dominant(line: &Utterance, turns: &[Turn]) -> Option<u32> {
  let mut spans = HashMap::<u32, u32>::new();
  for t in turns {
    let shared = line.end_ms.min(t.end_ms).saturating_sub(line.start_ms.max(t.start_ms));
    if shared > 0 {
      *spans.entry(t.speaker).or_default() += shared;
    }
  }
  let total = spans.values().sum::<u32>().max(line.end_ms - line.start_ms);
  spans.into_iter().find(|&(_, ms)| ms * 3 >= total * 2).map(|(id, _)| id)
}

fn speaker_labels(lines: &[Utterance], turns: &[Turn]) -> HashMap<u32, u32> {
  let mut ids = HashMap::new();
  for u in lines {
    if let (Some(native), Some(local)) = (u.speaker, dominant(u, turns)) {
      ids
        .entry(local)
        .and_modify(|id| {
          if *id != Some(native) {
            *id = None;
          }
        })
        .or_insert(Some(native));
    }
  }
  ids.into_iter().filter_map(|(k, v)| Some((k, v?))).collect()
}

// A local diarizer ID can map back to the voice already speaking in the MOSS line.
// Skip that estimate before separation, even if a second decode might change the words.
fn already_speaking(id: u32, target: &Turn, lines: &[Utterance]) -> bool {
  lines
    .iter()
    .any(|u| u.speaker == Some(id) && target.start_ms < u.end_ms && u.start_ms < target.end_ms)
}

fn novel(text: &str, target: &Turn, lines: &[Utterance]) -> bool {
  let normalize = |s: &str| {
    s.to_lowercase()
      .split(|c: char| !c.is_alphanumeric())
      .filter(|s| !s.is_empty())
      .collect::<Vec<_>>()
      .join(" ")
  };
  let words = normalize(text);
  !words.is_empty()
    && !lines.iter().any(|u| {
      u.start_ms <= target.end_ms + 400
        && target.start_ms <= u.end_ms + 400
        && format!(" {} ", normalize(&u.text)).contains(&format!(" {words} "))
    })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::serve::options::{RequestDefaults, TranscribeRequest};

  fn line(id: u32, start: u32, end: u32) -> Utterance {
    let mut u = Utterance::default();
    (u.start_ms, u.end_ms, u.speaker) = (start, end, Some(id));
    u
  }

  fn turn(id: u32, start: u32, end: u32) -> Turn {
    let mut t = Turn::default();
    (t.start_ms, t.end_ms, t.speaker) = (start, end, id);
    t
  }

  #[test]
  fn opt_in_requires_english_diarized_json() {
    let query = |q: &str| TranscribeRequest::from_query(q, RequestDefaults::default());
    assert!(query("").unwrap().second_pass.is_none());
    assert!(query("speaker_recovery=false").unwrap().second_pass.is_none());
    assert!(
      query("speaker_recovery=true&output=diarized_json&language=en").unwrap().second_pass
        == Some(SecondPass::Recover)
    );
    for q in [
      "speaker_recovery=true&language=en",
      "speaker_recovery=true&output=diarized_json&language=es",
      "speaker_recovery=yes",
    ] {
      assert_eq!(query(q).unwrap_err().status, 400);
    }
    let mut fields = vec![("speaker_recovery".into(), b"true".to_vec())];
    let form = |f: &[(String, Vec<u8>)]| {
      TranscribeRequest::from_form(f, RequestDefaults::default(), false, false)
    };
    assert_eq!(form(&fields).unwrap_err().status, 400);
    fields.push(("language".into(), b"en".to_vec()));
    fields.push(("response_format".into(), b"diarized_json".to_vec()));
    assert_eq!(form(&fields).unwrap().second_pass, Some(SecondPass::Recover));
  }

  #[test]
  fn overlap_is_explicit_and_never_combines_with_recovery() {
    use wavo::overlap::Model;
    let query = |q: &str| TranscribeRequest::from_query(q, RequestDefaults::default());
    for model in [Model::MultiTalker, Model::DiCoW] {
      let expected = Some(SecondPass::Candidates(model));
      let q = format!("overlap_model={}&language=en&output=diarized_json", model.name());
      assert_eq!(query(&q).unwrap().second_pass, expected);
      assert_eq!(query(&format!("{q}&speaker_recovery=true")).unwrap_err().status, 400);
      let fields = [
        ("overlap_model".into(), model.name().as_bytes().to_vec()),
        ("language".into(), b"en".to_vec()),
        ("response_format".into(), b"diarized_json".to_vec()),
      ];
      let req =
        TranscribeRequest::from_form(&fields, RequestDefaults::default(), false, false).unwrap();
      assert_eq!(req.second_pass, expected);
    }
    for q in [
      "overlap_model=multitalker&language=en",
      "overlap_model=dicow&output=diarized_json&language=es",
      "overlap_model=/tmp/model.gguf&output=diarized_json&language=en",
    ] {
      assert_eq!(query(q).unwrap_err().status, 400);
    }
  }

  #[test]
  fn disagreement_or_overlap_does_not_assign_an_identity() {
    let turns = [turn(1, 0, 3000), turn(2, 2000, 3000)];
    assert_eq!(dominant(&line(1, 2000, 3000), &turns), None);
    let a = line(9, 0, 1000);
    assert_eq!(speaker_labels(std::slice::from_ref(&a), &turns).get(&1), Some(&9));
    assert!(speaker_labels(&[a, line(7, 1000, 2000)], &turns).is_empty());
  }

  #[test]
  fn an_interruption_cannot_talk_over_the_same_native_speaker() {
    let lines = [line(7, 100, 800)];
    let target = turn(2, 600, 1000);
    assert!(already_speaking(7, &target, &lines));
    assert!(!already_speaking(2, &target, &lines));
    assert!(!already_speaking(7, &turn(2, 800, 1100), &lines));
  }

  #[test]
  fn do_not_echo_the_primary_voice() {
    let mut u = line(1, 100, 1300);
    u.text = "Well, yes I did.".into();
    let t = turn(2, 600, 900);
    assert!(!novel("YES!", &t, std::slice::from_ref(&u)));
    assert!(!novel("...", &t, std::slice::from_ref(&u)));
    assert!(novel("No.", &t, &[u]));
  }

  #[test]
  fn recorded_chunks_preserve_samples() {
    let mut recording = None;
    record(&mut recording, &[0.2, -0.9]).unwrap();
    record(&mut recording, &[0.5]).unwrap();
    let mut pcm = [0.0f32; 3];
    recording.unwrap().rewind().unwrap().read_exact(bytemuck::cast_slice_mut(&mut pcm)).unwrap();
    assert_eq!(pcm, [0.2, -0.9, 0.5]);
  }
}
