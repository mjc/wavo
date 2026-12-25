// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::time::Instant;

use super::options::ResponseFormat;
use crate::http::{Res, fail};

pub(super) const MAX_CONTEXT_VOICES: usize = 256;
const MAX_CONTEXT_CHARACTERS: usize = 512;
const MAX_CONTEXT_ASSOCIATIONS: usize = 512;

pub(super) fn check_speaker_context_opts(
  format: ResponseFormat,
  explicit_embeddings: Option<bool>,
  before_file: bool,
) -> Res<()> {
  if !format.is_diarized() {
    return Err(fail(400, "speaker_context requires response_format=diarized_json"));
  }
  if !before_file {
    return Err(fail(400, "speaker_context must be sent before file"));
  }
  if explicit_embeddings == Some(false) {
    return Err(fail(400, "speaker_context conflicts with include_embeddings=false"));
  }
  Ok(())
}

pub(super) fn validate_speaker_context(
  raw: &str,
  pin: wavo::EmbeddingPin<'_>,
  expected_dim: usize,
) -> Res<wavo::ValidatedDictionary> {
  let dict = parse_speaker_context(raw)?;
  wavo::ValidatedDictionary::new_with_dim(&dict, pin, expected_dim)
    .map_err(|e| fail(400, e.to_string()))
}

pub(super) fn match_validated_profiles(
  speaker_context: Option<&wavo::ValidatedDictionary>,
  profiles: Option<&[wavo::SpeakerProfile]>,
) -> Res<Option<Vec<wavo::ProfileMatch>>> {
  let (Some(dict), Some(profs)) = (speaker_context, profiles) else {
    return Ok(None);
  };
  // The dictionary was validated at the request boundary; any error here comes from server
  // speaker-profile embeddings and is an internal error (HTTP 500), not a bad request.
  dict
    .match_profiles(profs, &wavo::MatchOptions::default())
    .map(Some)
    .map_err(|e| fail(500, format!("matching speakers: {e}")))
}

pub(super) fn parse_speaker_context(raw: &str) -> Res<wavo::VoiceDictionary> {
  let val: serde_json::Value =
    serde_json::from_str(raw).map_err(|_| fail(400, "speaker_context is not valid JSON"))?;
  let obj = val.as_object().ok_or_else(|| fail(400, "speaker_context must be a JSON object"))?;
  if obj.is_empty() {
    return Ok(wavo::VoiceDictionary::default());
  }
  match obj.get("version").and_then(serde_json::Value::as_u64) {
    Some(1) => {}
    Some(v) => return Err(fail(400, format!("unsupported speaker_context version {v}"))),
    None => return Err(fail(400, "speaker_context requires integer version: 1")),
  }

  let opt_str = |key: &str| -> Res<String> {
    match obj.get(key) {
      None | Some(serde_json::Value::Null) => Ok(String::new()),
      Some(v) => v
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| fail(400, format!("speaker_context.{key} must be a string"))),
    }
  };
  let mut dict = wavo::VoiceDictionary::default();
  dict.embedding_model = opt_str("embedding_model")?;
  dict.embedding_revision = opt_str("embedding_revision")?;

  if let Some(voices_val) = obj.get("voices") {
    let arr =
      voices_val.as_array().ok_or_else(|| fail(400, "speaker_context.voices must be an array"))?;
    if arr.len() > MAX_CONTEXT_VOICES {
      return Err(fail(
        400,
        format!("speaker_context.voices exceeds max {MAX_CONTEXT_VOICES} entries"),
      ));
    }
    for (i, item) in arr.iter().enumerate() {
      let vo = item
        .as_object()
        .ok_or_else(|| fail(400, format!("speaker_context.voices[{i}] must be an object")))?;
      let id = vo
        .get("id")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| fail(400, format!("speaker_context.voices[{i}].id must be a string")))?;
      let emb_arr = vo.get("embedding").and_then(serde_json::Value::as_array).ok_or_else(|| {
        fail(400, format!("speaker_context.voices[{i}].embedding must be an array"))
      })?;
      let mut embedding = Vec::with_capacity(emb_arr.len());
      for x in emb_arr {
        let f = x.as_f64().ok_or_else(|| {
          fail(400, format!("speaker_context.voices[{i}].embedding must contain numbers"))
        })?;
        if !f.is_finite() {
          return Err(fail(
            400,
            format!("speaker_context.voices[{i}].embedding contains a non-finite number"),
          ));
        }
        embedding.push(f as f32);
      }
      let mut v = wavo::KnownVoice::default();
      v.id = id.to_string();
      v.embedding = embedding;
      dict.voices.push(v);
    }
  }

  if let Some(chars_val) = obj.get("characters") {
    let arr = chars_val
      .as_array()
      .ok_or_else(|| fail(400, "speaker_context.characters must be an array"))?;
    if arr.len() > MAX_CONTEXT_CHARACTERS {
      return Err(fail(
        400,
        format!("speaker_context.characters exceeds max {MAX_CONTEXT_CHARACTERS} entries"),
      ));
    }
    for (i, item) in arr.iter().enumerate() {
      let co = item
        .as_object()
        .ok_or_else(|| fail(400, format!("speaker_context.characters[{i}] must be an object")))?;
      let id = co
        .get("id")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| fail(400, format!("speaker_context.characters[{i}].id must be a string")))?;
      let name = co.get("name").and_then(serde_json::Value::as_str).ok_or_else(|| {
        fail(400, format!("speaker_context.characters[{i}].name must be a string"))
      })?;
      let mut aliases = Vec::new();
      if let Some(av) = co.get("aliases") {
        let a_arr = av.as_array().ok_or_else(|| {
          fail(400, format!("speaker_context.characters[{i}].aliases must be an array"))
        })?;
        for a in a_arr {
          let s = a.as_str().ok_or_else(|| {
            fail(400, format!("speaker_context.characters[{i}].aliases must contain strings"))
          })?;
          aliases.push(s.to_string());
        }
      }
      let mut c = wavo::CharacterEntry::default();
      c.id = id.to_string();
      c.name = name.to_string();
      c.aliases = aliases;
      dict.characters.push(c);
    }
  }

  if let Some(assocs_val) = obj.get("associations") {
    let arr = assocs_val
      .as_array()
      .ok_or_else(|| fail(400, "speaker_context.associations must be an array"))?;
    if arr.len() > MAX_CONTEXT_ASSOCIATIONS {
      return Err(fail(
        400,
        format!("speaker_context.associations exceeds max {MAX_CONTEXT_ASSOCIATIONS} entries"),
      ));
    }
    for (i, item) in arr.iter().enumerate() {
      let ao = item
        .as_object()
        .ok_or_else(|| fail(400, format!("speaker_context.associations[{i}] must be an object")))?;
      let voice_id = ao.get("voice_id").and_then(serde_json::Value::as_str).ok_or_else(|| {
        fail(400, format!("speaker_context.associations[{i}].voice_id must be a string"))
      })?;
      let character_id =
        ao.get("character_id").and_then(serde_json::Value::as_str).ok_or_else(|| {
          fail(400, format!("speaker_context.associations[{i}].character_id must be a string"))
        })?;
      let status = match ao.get("status").and_then(serde_json::Value::as_str) {
        None | Some("proposed") => wavo::AssociationStatus::Proposed,
        Some("confirmed") => wavo::AssociationStatus::Confirmed,
        Some("rejected") => wavo::AssociationStatus::Rejected,
        Some(other) => {
          return Err(fail(
            400,
            format!("speaker_context.associations[{i}].status {other:?} is invalid"),
          ));
        }
      };
      let mut a = wavo::VoiceAssociation::default();
      a.voice_id = voice_id.to_string();
      a.character_id = character_id.to_string();
      a.status = status;
      dict.associations.push(a);
    }
  }

  Ok(dict)
}

type Clustered<'a> = (Option<&'a [wavo::Turn]>, Option<Vec<wavo::SpeakerProfile>>);

pub(super) fn cluster_transcript_reservoir(
  t: &mut wavo::Transcript,
  reservoir: &wavo::SpanReservoir,
  total_samples: usize,
  clusterer: &wavo::SpeakerEmbedder,
  want_profiles: bool,
) -> Res<Option<Vec<wavo::SpeakerProfile>>> {
  let mut utterances = t.utterances(&[]);
  if utterances.is_empty() && !want_profiles {
    return Ok(None);
  }
  let t0 = Instant::now();
  let ((before, after), profiles) = clusterer
    ._relink_reservoir(reservoir, &mut utterances, &mut t.events, want_profiles)
    .map_err(|e| fail(500, format!("clustering speakers: {e}")))?;
  eprintln!(
    "cluster {before} -> {after} speakers ({:.1} s of audio, {} ms)",
    total_samples as f64 / 16_000.0,
    t0.elapsed().as_millis()
  );
  t.utterances = utterances;
  Ok(want_profiles.then_some(profiles))
}

pub(super) fn cluster_transcript<'a>(
  t: &mut wavo::Transcript,
  pcm: &[f32],
  turns: Option<&'a [wavo::Turn]>,
  clusterer: Option<&wavo::SpeakerEmbedder>,
  want_profiles: bool,
) -> Res<Clustered<'a>> {
  let Some(c) = clusterer else { return Ok((turns, None)) };
  let mut utterances = t.utterances(turns.unwrap_or_default());
  // MOSS can attribute an event to a speaker even when the recording has no dialogue.
  if utterances.is_empty() && !want_profiles {
    return Ok((turns, None));
  }
  let t0 = Instant::now();
  let ((before, after), profiles) = if want_profiles {
    let (counts, p) = c
      .relink_profiles(pcm, &mut utterances, &mut t.events)
      .map_err(|e| fail(500, format!("clustering speakers: {e}")))?;
    (counts, Some(p))
  } else {
    let counts = c
      .relink_slice(pcm, &mut utterances, &mut t.events)
      .map_err(|e| fail(500, format!("clustering speakers: {e}")))?;
    (counts, None)
  };
  eprintln!(
    "cluster {before} -> {after} speakers ({:.1} s of audio, {} ms)",
    pcm.len() as f64 / 16_000.0,
    t0.elapsed().as_millis()
  );
  t.utterances = utterances;
  Ok((None, profiles))
}
