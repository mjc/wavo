// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The renderings of a transcript: `--json`, and for `wavo serve` OpenAI's `verbose_json` and
//! `diarized_json`; with `--diarize` by speaker, and a diarization model's turns alone. Subtitles
//! are in `subtitles`.

use std::fmt::Write;

use wavo::{AcousticEvent, Transcript, Turn, Utterance};

use crate::subtitles::{Cue, time};

/// `{"text": ..., "language": ..., "tokens": [{"id", "piece", "start_ms"}, ...]}`, one token per
/// line; `language` only when the model says it. With `utterances`,
/// `"utterances": [{"speaker", "start_ms", "end_ms", "text"}, ...]` follow; speakers count from 1,
/// `null` when unknown.
pub fn json(t: &Transcript, utterances: Option<&[Utterance]>) -> String {
  let mut out = String::with_capacity(t.text.len() + t.tokens.len().saturating_mul(48) + 64);
  out.push_str("{\"text\": ");
  push_quoted(&mut out, &t.text);
  if let Some(l) = t.language.as_deref() {
    out.push_str(", \"language\": ");
    push_quoted(&mut out, l);
  }
  out.push_str(", \"tokens\": [");
  for (i, token) in t.tokens.iter().enumerate() {
    if i > 0 {
      out.push(',');
    }
    write!(out, "\n  {{\"id\": {}, \"piece\": ", token.id).unwrap();
    push_quoted(&mut out, &token.piece);
    write!(out, ", \"start_ms\": {}}}", token.start_ms).unwrap();
  }

  out.push_str(if t.tokens.is_empty() { "]" } else { "\n]" });
  if let Some(utterances) = utterances {
    out.push_str(", \"utterances\": [");
    for (i, u) in utterances.iter().enumerate() {
      if i > 0 {
        out.push(',');
      }
      out.push_str("\n  {\"speaker\": ");
      write_speaker_num(&mut out, u.speaker);
      write!(out, ", \"start_ms\": {}, \"end_ms\": {}, \"text\": ", u.start_ms, u.end_ms).unwrap();
      push_quoted(&mut out, &u.text);
      out.push('}');
    }
    out.push_str(if utterances.is_empty() { "]" } else { "\n]" });
  }

  if !t.events.is_empty() {
    out.push_str(", \"events\": [");
    for (i, e) in t.events.iter().enumerate() {
      if i > 0 {
        out.push(',');
      }
      out.push_str("\n  {\"speaker\": ");
      write_speaker_num(&mut out, e.speaker);
      write!(out, ", \"start_ms\": {}, \"end_ms\": {}, \"label\": ", e.start_ms, e.end_ms).unwrap();
      push_quoted(&mut out, &e.label);
      out.push('}');
    }
    out.push_str("\n]");
  }

  out.push('}');
  out
}

/// `Speaker 1: text` per utterance, one per line.
pub fn by_speaker(utterances: &[Utterance]) -> String {
  let mut out = String::new();
  for u in utterances {
    write_label(&mut out, u.speaker);
    out.push_str(": ");
    out.push_str(&u.text);
    out.push('\n');
  }
  out
}

fn write_speaker_num(out: &mut String, speaker: Option<u32>) {
  match speaker {
    Some(s) => write!(out, "{}", s + 1).unwrap(),
    None => out.push_str("null"),
  }
}

fn write_label(out: &mut String, speaker: Option<u32>) {
  match speaker {
    Some(s) => write!(out, "Speaker {}", s + 1).unwrap(),
    None => out.push_str("Speaker ?"),
  }
}

/// A diarization model's turns: `00:00:00.320 --> 00:00:02.400  Speaker 1` per line, or with
/// `json` `{"turns": [{"speaker", "start_ms", "end_ms"}, ...]}` (speakers from 1).
pub fn turns(turns: &[Turn], json: bool) -> String {
  let mut out = String::new();
  if !json {
    for t in turns {
      let (start, end) = (time(t.start_ms, '.'), time(t.end_ms, '.'));
      write!(out, "{start} --> {end}  ").unwrap();
      write_label(&mut out, Some(t.speaker));
      out.push('\n');
    }
    return out;
  }

  out.push_str("{\"turns\": [");
  for (i, t) in turns.iter().enumerate() {
    if i > 0 {
      out.push(',');
    }
    write!(
      out,
      "\n  {{\"speaker\": {}, \"start_ms\": {}, \"end_ms\": {}}}",
      t.speaker + 1,
      t.start_ms,
      t.end_ms
    )
    .unwrap();
  }
  out.push_str(if turns.is_empty() { "]}\n" } else { "\n]}\n" });
  out
}

/// Appends `s` as a JSON-quoted string to `out`.
pub fn push_quoted(out: &mut String, s: &str) {
  out.push('"');
  for c in s.chars() {
    match c {
      '"' | '\\' => {
        out.push('\\');
        out.push(c);
      }
      '\n' => out.push_str("\\n"),
      c if c < ' ' => write!(out, "\\u{:04x}", c as u32).unwrap(),
      c => out.push(c),
    }
  }
  out.push('"');
}

/// A JSON string.
pub fn quote(s: &str) -> String {
  let mut out = String::with_capacity(s.len() + 2);
  push_quoted(&mut out, s);
  out
}

/// Stem RMS values and energy shares computed from `[music, sfx, speech]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StemStats {
  pub rms: [f64; 3],
  pub energy_share_pct: [f64; 3],
}

/// Computes per-stem RMS and percentage energy shares for `[music, sfx, speech]`.
pub fn stem_stats(stems: &[Vec<f32>; 3]) -> StemStats {
  let energies: [f64; 3] =
    std::array::from_fn(|i| stems[i].iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>());
  let rms: [f64; 3] = std::array::from_fn(|i| {
    if stems[i].is_empty() { 0.0 } else { (energies[i] / stems[i].len() as f64).sqrt() }
  });
  let total: f64 = energies.iter().sum();
  let energy_share_pct =
    std::array::from_fn(|i| if total > 0.0 { 100.0 * energies[i] / total } else { 0.0 });
  StemStats { rms, energy_share_pct }
}

/// Compact stderr summary for soundtrack separation: elapsed time, stem count, RMS, and energy
/// shares (never dialogue text).
pub fn separation_summary(
  stems: &[Vec<f32>; 3],
  elapsed_ms: f64,
  device: impl std::fmt::Display,
) -> String {
  let stats = stem_stats(stems);
  format!(
    "separation ({device}): {:.1} ms, {} stems, \
     music rms {:.4} ({:.1}%), sfx rms {:.4} ({:.1}%), speech rms {:.4} ({:.1}%)",
    elapsed_ms,
    stems.len(),
    stats.rms[0],
    stats.energy_share_pct[0],
    stats.rms[1],
    stats.energy_share_pct[1],
    stats.rms[2],
    stats.energy_share_pct[2],
  )
}

/// Opt-in metadata attached to `verbose_json` and `diarized_json` when `separate=true`.
#[derive(Clone, Debug, PartialEq)]
pub struct SeparationMeta {
  pub model: String,
  pub sample_rate: usize,
  pub duration_ms: u64,
  pub stats: StemStats,
}

/// Optional preprocessing metadata appended to `verbose_json`.
#[derive(Clone, Copy, Default)]
pub struct VerboseMeta<'a> {
  pub channel_selection: Option<&'a crate::audio::ChannelSelection>,
  pub separation: Option<&'a SeparationMeta>,
}

fn write_separation(out: &mut String, sep: &SeparationMeta) {
  out.push_str("{\"model\": ");
  push_quoted(out, &sep.model);
  write!(
    out,
    ", \"sample_rate\": {}, \"duration_ms\": {}, \
     \"stems\": [\"music\", \"sfx\", \"speech\"], \
     \"music_rms\": {:.6}, \"sfx_rms\": {:.6}, \"speech_rms\": {:.6}}}",
    sep.sample_rate, sep.duration_ms, sep.stats.rms[0], sep.stats.rms[1], sep.stats.rms[2],
  )
  .unwrap();
}

/// OpenAI's `verbose_json`: the text, the cues as segments and, from token times, the words, with
/// times in seconds. `language` is the code asked for, or empty; `task` is `"transcribe"` or
/// `"translate"`.
pub fn verbose_json(
  text: &str,
  tokens: &[wavo::Token],
  cues: &[Cue],
  language: &str,
  audio_ms: u32,
  task: &str,
  channel_selection: Option<&crate::audio::ChannelSelection>,
) -> String {
  verbose_json_meta(
    text,
    tokens,
    cues,
    language,
    audio_ms,
    task,
    VerboseMeta { channel_selection, separation: None },
  )
}

/// [`verbose_json`] with optional channel-selection and soundtrack-separation metadata.
pub fn verbose_json_meta(
  text: &str,
  tokens: &[wavo::Token],
  cues: &[Cue],
  language: &str,
  audio_ms: u32,
  task: &str,
  meta: VerboseMeta<'_>,
) -> String {
  let mut out = String::with_capacity(text.len() + cues.len().saturating_mul(128) + 128);
  out.push_str("{\"task\": ");
  push_quoted(&mut out, task);
  out.push_str(", \"language\": ");
  push_quoted(&mut out, language);
  out.push_str(", \"duration\": ");
  write_secs(&mut out, audio_ms);
  out.push_str(", \"text\": ");
  push_quoted(&mut out, text);
  out.push_str(", \"segments\": [");
  for (i, c) in cues.iter().enumerate() {
    if i > 0 {
      out.push(',');
    }
    write!(out, "\n  {{\"id\": {i}, \"seek\": 0, \"start\": ").unwrap();
    write_secs(&mut out, c.start);
    out.push_str(", \"end\": ");
    write_secs(&mut out, c.end);
    out.push_str(", \"text\": ");
    push_quoted(&mut out, &c.text);
    out.push_str(", \"tokens\": [");
    for (j, token) in tokens[c.tokens.clone()].iter().enumerate() {
      if j > 0 {
        out.push_str(", ");
      }
      write!(out, "{}", token.id).unwrap();
    }
    out.push_str("], \"temperature\": 0.0}");
  }

  out.push_str(if cues.is_empty() { "]" } else { "\n]" });
  let mut has_words = false;
  for (start, end, word) in cues.iter().flat_map(|c| &c.words) {
    if !has_words {
      out.push_str(", \"words\": [");
      has_words = true;
    } else {
      out.push(',');
    }
    out.push_str("\n  {\"word\": ");
    push_quoted(&mut out, word);
    out.push_str(", \"start\": ");
    write_secs(&mut out, *start);
    out.push_str(", \"end\": ");
    write_secs(&mut out, *end);
    out.push('}');
  }
  if has_words {
    out.push_str("\n]");
  }
  if let Some(sel) = meta.channel_selection {
    out.push_str(", \"channel_selection\": ");
    write_channel_selection(&mut out, sel);
  }
  if let Some(sep) = meta.separation {
    out.push_str(", \"separation\": ");
    write_separation(&mut out, sep);
  }
  out.push('}');
  out
}

/// Utterances of a model without word times (Whisper) end where the next starts, the last at
/// `audio_ms`, as its cues do: the library ends them a word's length after their start.
pub fn stretch(utterances: &mut [Utterance], audio_ms: u32) {
  let nexts: Vec<u32> = utterances.iter().skip(1).map(|u| u.start_ms).chain([audio_ms]).collect();
  utterances.iter_mut().zip(nexts).for_each(|(u, next)| u.end_ms = next.max(u.start_ms));
}

/// Writes speaker tag for `diarized_json`: `S1`, `S2`, … (1-based, consistent past 26 speakers),
/// or `S?` when unattributed.
fn write_speaker_tag(out: &mut String, speaker: Option<u32>) {
  match speaker {
    Some(id) => write!(out, "S{}", id + 1).unwrap(),
    None => out.push_str("S?"),
  }
}

#[cfg(test)]
fn speaker_tag(speaker: Option<u32>) -> String {
  let mut out = String::new();
  write_speaker_tag(&mut out, speaker);
  out
}

pub struct Overlap {
  pub model: wavo::overlap::Model,
  pub rows: Vec<Utterance>,
}

/// Inputs for OpenAI's `diarized_json` response format.
pub struct Diarized<'a> {
  pub overlap: Option<&'a Overlap>,
  pub text: &'a str,
  pub utterances: &'a [Utterance],
  pub events: &'a [AcousticEvent],
  pub audio_ms: u32,
  pub task: &'a str,
  pub profiles: Option<&'a [wavo::SpeakerProfile]>,
  pub matches: Option<&'a [wavo::ProfileMatch]>,
  pub proposed_associations: Option<&'a [wavo::ProposedAssociation]>,
  pub channel_selection: Option<&'a crate::audio::ChannelSelection>,
  pub separation: Option<&'a SeparationMeta>,
}

fn write_channel_selection(out: &mut String, sel: &crate::audio::ChannelSelection) {
  out.push_str("{\"mode\": ");
  push_quoted(out, sel.mode.as_str());
  out.push_str(", \"selected_source\": ");
  push_quoted(out, sel.selected_source.as_str());
  out.push_str(", \"fallback_reason\": ");
  write_opt_str(out, sel.fallback_reason.map(crate::audio::FallbackReason::as_str));
  write!(
    out,
    ", \"fallback_windows\": {}, \"fallback_spans\": {}, \"whole_track_fallback\": {}}}",
    sel.fallback_windows, sel.fallback_spans, sel.whole_track_fallback,
  )
  .unwrap();
}

fn write_opt_f64(out: &mut String, val: Option<f64>) {
  match val {
    Some(c) if c.is_finite() => write!(out, "{c:.4}").unwrap(),
    _ => out.push_str("null"),
  }
}

fn write_opt_str(out: &mut String, val: Option<&str>) {
  match val {
    Some(s) => push_quoted(out, s),
    None => out.push_str("null"),
  }
}

/// Returns the catalog embedding pin for wavo's speaker clusterer.
pub(crate) fn clusterer_pin() -> wavo::EmbeddingPin<'static> {
  let model = wavo::hub::lookup(crate::CLUSTERER).expect("the clusterer is a catalog model");
  wavo::EmbeddingPin::new(model.name, model.revision())
}

fn write_match(out: &mut String, m: &wavo::ProfileMatch) {
  match &m.outcome {
    wavo::MatchOutcome::Matched {
      voice_id,
      cosine,
      second_cosine,
      margin,
      character_id,
      character_name,
      association_status,
    } => {
      out.push_str("{\"voice_id\": ");
      push_quoted(out, voice_id);
      out.push_str(", \"cosine\": ");
      write_opt_f64(out, Some(*cosine));
      out.push_str(", \"second_cosine\": ");
      write_opt_f64(out, *second_cosine);
      out.push_str(", \"margin\": ");
      write_opt_f64(out, *margin);
      out.push_str(", \"abstain_reason\": null, \"character_id\": ");
      write_opt_str(out, character_id.as_deref());
      out.push_str(", \"name\": ");
      write_opt_str(out, character_name.as_deref());
      out.push_str(", \"association_status\": ");
      write_opt_str(out, association_status.map(wavo::AssociationStatus::as_str));
      out.push('}');
    }
    wavo::MatchOutcome::Abstained { reason, cosine, second_cosine, margin } => {
      out.push_str("{\"voice_id\": null, \"cosine\": ");
      write_opt_f64(out, *cosine);
      out.push_str(", \"second_cosine\": ");
      write_opt_f64(out, *second_cosine);
      out.push_str(", \"margin\": ");
      write_opt_f64(out, *margin);
      out.push_str(", \"abstain_reason\": ");
      push_quoted(out, reason.as_str());
      out.push_str(", \"character_id\": null, \"name\": null, \"association_status\": null}");
    }
    _ => unreachable!("unhandled MatchOutcome variant"),
  }
}

fn write_proposed_updates(
  out: &mut String,
  profiles: &[wavo::SpeakerProfile],
  matches: &[wavo::ProfileMatch],
) {
  out.push('[');
  let mut first = true;
  for (p, m) in profiles
    .iter()
    .zip(matches)
    .filter(|(_, m)| m.enroll_action == wavo::EnrollAction::AddObservation)
  {
    let wavo::MatchOutcome::Matched { voice_id, cosine, margin, .. } = &m.outcome else {
      continue;
    };
    if !first {
      out.push(',');
    }
    first = false;
    out.push_str("\n  {\"speaker\": \"");
    write_speaker_tag(out, Some(p.id));
    out.push_str("\", \"voice_id\": ");
    push_quoted(out, voice_id);
    write!(
      out,
      ", \"action\": \"{}\", \"reason\": \"{}\", \"clean_ms\": {}, \"min_pair_cos\": ",
      m.enroll_action.as_str(),
      m.enroll_reason.as_str(),
      p.clean_ms,
    )
    .unwrap();
    write_opt_f64(out, p.min_pair_cos);
    out.push_str(", \"cosine\": ");
    write_opt_f64(out, Some(*cosine));
    out.push_str(", \"margin\": ");
    write_opt_f64(out, *margin);
    out.push('}');
  }
  out.push_str(if first { "]" } else { "\n]" });
}

fn write_embedding(out: &mut String, vec: Option<&[f32]>) {
  match vec {
    Some(v) if v.iter().all(|x| x.is_finite()) => {
      out.push('[');
      for (i, x) in v.iter().enumerate() {
        if i > 0 {
          out.push_str(", ");
        }
        write!(out, "{x:.6}").unwrap();
      }
      out.push(']');
    }
    _ => out.push_str("null"),
  }
}

fn write_members(out: &mut String, members: &[wavo::SpeakerMember]) {
  out.push('[');
  for (i, m) in members.iter().enumerate() {
    if i > 0 {
      out.push_str(", ");
    }
    write!(out, "{{\"speech_ms\": {}, \"clean_ms\": {}, \"spans\": [", m.speech_ms, m.clean_ms)
      .unwrap();
    for (j, &(a, b)) in m.spans.iter().enumerate() {
      if j > 0 {
        out.push_str(", ");
      }
      out.push('[');
      write_secs(out, a);
      out.push_str(", ");
      write_secs(out, b);
      out.push(']');
    }
    out.push_str("], \"embedding\": ");
    write_embedding(out, m.embedding.as_deref());
    out.push('}');
  }
  out.push(']');
}

fn write_proposed_associations(out: &mut String, proposals: &[wavo::ProposedAssociation]) {
  out.push('[');
  for (i, p) in proposals.iter().enumerate() {
    if i > 0 {
      out.push(',');
    }
    out.push_str("\n  {\"speaker\": \"");
    write_speaker_tag(out, Some(p.speaker_id));
    out.push_str("\", \"voice_id\": ");
    push_quoted(out, &p.voice_id);
    out.push_str(", \"character_id\": ");
    push_quoted(out, &p.character_id);
    out.push_str(", \"character_name\": ");
    push_quoted(out, &p.character_name);
    write!(out, ", \"confidence\": {:.2}, \"uncertainty\": ", p.confidence).unwrap();
    push_quoted(out, p.uncertainty);
    out.push_str(", \"evidence\": [");
    for (j, e) in p.evidence.iter().enumerate() {
      if j > 0 {
        out.push_str(", ");
      }
      push_quoted(out, e);
    }
    out.push_str("]}");
  }
  out.push_str(if proposals.is_empty() { "]" } else { "\n]" });
}

/// OpenAI's `diarized_json`: the text, and the utterances as segments with times in seconds and
/// speakers as `S1`, `S2`, … (`S1` for the first to talk and when there were no turns), plus
/// non-speech `events` when present, optional `"speakers"` voiceprint profiles (with the
/// clusterer's catalog pin), and, when `matches` is `Some`, `"match"` on each speaker entry plus
/// top-level `"proposed_updates"`, and, when `proposed_associations` is `Some`, top-level
/// `"proposed_associations"`.
pub fn diarized_json(d: &Diarized<'_>) -> String {
  let mut out = String::with_capacity(d.text.len() + d.utterances.len().saturating_mul(128) + 128);
  out.push_str("{\"task\": ");
  push_quoted(&mut out, d.task);
  out.push_str(", \"duration\": ");
  write_secs(&mut out, d.audio_ms);
  out.push_str(", \"text\": ");
  push_quoted(&mut out, d.text);
  out.push_str(", \"segments\": [");
  for (i, u) in d.utterances.iter().enumerate() {
    if i > 0 {
      out.push(',');
    }
    write!(out, "\n  {{\"type\": \"transcript.text.segment\", \"id\": \"seg_{i}\", \"start\": ")
      .unwrap();
    write_secs(&mut out, u.start_ms);
    out.push_str(", \"end\": ");
    write_secs(&mut out, u.end_ms);
    out.push_str(", \"text\": ");
    push_quoted(&mut out, &u.text);
    out.push_str(", \"speaker\": \"");
    write_speaker_tag(&mut out, u.speaker);
    out.push_str("\"}");
  }

  out.push_str(if d.utterances.is_empty() { "]" } else { "\n]" });
  if !d.events.is_empty() {
    out.push_str(", \"events\": [");
    for (i, e) in d.events.iter().enumerate() {
      if i > 0 {
        out.push(',');
      }
      out.push_str("\n  {\"speaker\": \"");
      write_speaker_tag(&mut out, e.speaker);
      out.push_str("\", \"start\": ");
      write_secs(&mut out, e.start_ms);
      out.push_str(", \"end\": ");
      write_secs(&mut out, e.end_ms);
      out.push_str(", \"label\": ");
      push_quoted(&mut out, &e.label);
      out.push('}');
    }
    out.push_str("\n]");
  }
  if let Some(overlap) = d.overlap {
    out.push_str(", \"overlap_model\": ");
    push_quoted(&mut out, overlap.model.name());
    out.push_str(", \"overlap_candidates\": [");
    for (i, row) in overlap.rows.iter().enumerate() {
      if i > 0 {
        out.push(',');
      }
      out.push_str("{\"start\": ");
      write_secs(&mut out, row.start_ms);
      out.push_str(", \"end\": ");
      write_secs(&mut out, row.end_ms);
      out.push_str(", \"speaker_slot\": ");
      match row.speaker {
        Some(slot) => write!(out, "{slot}").unwrap(),
        None => out.push_str("null"),
      }
      out.push_str(", \"text\": ");
      push_quoted(&mut out, &row.text);
      out.push('}');
    }
    out.push(']');
  }
  if let Some(profiles) = d.profiles {
    let pin = clusterer_pin();
    out.push_str(", \"embedding_model\": ");
    push_quoted(&mut out, pin.model);
    out.push_str(", \"embedding_revision\": ");
    push_quoted(&mut out, pin.revision);
    out.push_str(", \"speakers\": [");
    for (i, p) in profiles.iter().enumerate() {
      if i > 0 {
        out.push(',');
      }
      out.push_str("\n  {\"id\": \"");
      write_speaker_tag(&mut out, Some(p.id));
      write!(
        out,
        "\", \"speech_ms\": {}, \"clean_ms\": {}, \"merged_from\": {}, \"min_pair_cos\": ",
        p.speech_ms, p.clean_ms, p.merged_from
      )
      .unwrap();
      write_opt_f64(&mut out, p.min_pair_cos);
      out.push_str(", \"embedding\": ");
      write_embedding(&mut out, p.embedding.as_deref());
      out.push_str(", \"members\": ");
      write_members(&mut out, &p.members);
      if let Some(m) = d.matches.and_then(|ms| ms.get(i)) {
        out.push_str(", \"match\": ");
        write_match(&mut out, m);
      }
      out.push('}');
    }
    out.push_str(if profiles.is_empty() { "]" } else { "\n]" });
    if let Some(matches) = d.matches {
      out.push_str(", \"proposed_updates\": ");
      write_proposed_updates(&mut out, profiles, matches);
    }
  }
  if let Some(proposals) = d.proposed_associations {
    out.push_str(", \"proposed_associations\": ");
    write_proposed_associations(&mut out, proposals);
  }
  if let Some(sel) = d.channel_selection {
    out.push_str(", \"channel_selection\": ");
    write_channel_selection(&mut out, sel);
  }
  if let Some(sep) = d.separation {
    out.push_str(", \"separation\": ");
    write_separation(&mut out, sep);
  }

  out.push('}');
  out
}

/// Appends milliseconds as exact decimal seconds: `1.5`, `0.04`, `2.0`.
fn write_secs(out: &mut String, ms: u32) {
  write!(out, "{}.", ms / 1000).unwrap();
  let frac = ms % 1000;
  if frac == 0 {
    out.push('0');
  } else if frac.is_multiple_of(100) {
    write!(out, "{}", frac / 100).unwrap();
  } else if frac.is_multiple_of(10) {
    write!(out, "{:02}", frac / 10).unwrap();
  } else {
    write!(out, "{frac:03}").unwrap();
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::subtitles::tests::tokens;
  use crate::subtitles::{cues, speaker_cues, srt};

  #[test]
  fn overlap_candidates_are_separate_and_optional() {
    let mut d = Diarized {
      overlap: None,
      text: "Keep me.",
      utterances: &[],
      events: &[],
      audio_ms: 2000,
      task: "transcribe",
      profiles: None,
      matches: None,
      proposed_associations: None,
      channel_selection: None,
      separation: None,
    };
    let render =
      |d: &Diarized<'_>| serde_json::from_str::<serde_json::Value>(&diarized_json(d)).unwrap();
    let original = render(&d);
    assert!(original.get("overlap_candidates").is_none());
    let empty = Overlap { model: wavo::overlap::Model::DiCoW, rows: vec![] };
    d.overlap = Some(&empty);
    assert_eq!(render(&d)["overlap_candidates"], serde_json::json!([]));
    let mut u = Utterance::default();
    (u.start_ms, u.end_ms, u.speaker, u.text) = (1010, 1725, Some(3), "a \"reply\"".into());
    let result = Overlap { model: empty.model, rows: vec![u] };
    d.overlap = Some(&result);
    let mut trial = render(&d);
    let obj = trial.as_object_mut().unwrap();
    assert_eq!(obj.remove("overlap_model").unwrap(), "dicow");
    assert_eq!(
      obj.remove("overlap_candidates").unwrap(),
      serde_json::json!([
        {"start":1.01,"end":1.725,"speaker_slot":3,"text":"a \"reply\""}
      ])
    );
    assert_eq!(original, trial);
  }

  #[test]
  fn json_escapes() {
    let mut t = Transcript::default();
    (t.text, t.tokens) = ("a \"b\"\\\n\u{1}é".into(), tokens(&[("▁a", 40)]));
    let expected = "{\"text\": \"a \\\"b\\\"\\\\\\n\\u0001é\", \"tokens\": [\n  {\"id\": 0, \"piece\": \"▁a\", \"start_ms\": 40}\n]}";
    assert_eq!(json(&t, None), expected);
    assert_eq!(json(&Transcript::default(), None), "{\"text\": \"\", \"tokens\": []}");
  }

  #[test]
  fn verbose_json_segments_and_words() {
    let mut t = Transcript::default();
    let pieces = [("▁Hel", 0), ("lo", 80), ("▁you.", 400), ("▁Go", 4000)];
    (t.text, t.tokens) = ("Hello you. Go".into(), tokens(&pieces));
    let cues = cues(&t.tokens, &[], 4500, true);
    assert_eq!(
      verbose_json(&t.text, &t.tokens, &cues, "en", 4500, "transcribe", None),
      "{\"task\": \"transcribe\", \"language\": \"en\", \"duration\": 4.5, \"text\": \"Hello you. Go\", \"segments\": [\
       \n  {\"id\": 0, \"seek\": 0, \"start\": 0.0, \"end\": 1.4, \"text\": \"Hello you.\", \"tokens\": [0, 1, 2], \"temperature\": 0.0},\
       \n  {\"id\": 1, \"seek\": 0, \"start\": 4.0, \"end\": 4.5, \"text\": \"Go\", \"tokens\": [3], \"temperature\": 0.0}\
       \n], \"words\": [\
       \n  {\"word\": \"Hello\", \"start\": 0.0, \"end\": 0.4},\
       \n  {\"word\": \"you.\", \"start\": 0.4, \"end\": 1.4},\
       \n  {\"word\": \"Go\", \"start\": 4.0, \"end\": 4.5}\
       \n]}"
    );
    // Segment times only: no words.
    let cues = crate::subtitles::cues(&t.tokens, &[], 4500, false);
    let json = verbose_json(&t.text, &t.tokens, &cues, "", 4500, "transcribe", None);
    assert!(json.contains("\"language\": \"\"") && !json.contains("words"), "{json}");
    assert!(json.ends_with("\"temperature\": 0.0}\n]}"), "{json}");
    let empty = verbose_json("", &[], &[], "", 40, "transcribe", None);
    assert!(empty.ends_with("\"duration\": 0.04, \"text\": \"\", \"segments\": []}"), "{empty}");
  }

  fn turn(speaker: u32, start_ms: u32, end_ms: u32) -> Turn {
    let mut t = Turn::default();
    (t.speaker, t.start_ms, t.end_ms) = (speaker, start_ms, end_ms);
    t
  }

  #[test]
  fn by_speakers() {
    let mut t = Transcript::default();
    let pieces = [("▁Hi.", 0), ("▁Yes.", 1000), ("▁And", 4000), ("▁then", 4200)];
    (t.text, t.tokens) = ("Hi. Yes. And then".into(), tokens(&pieces));
    let u = t.utterances(&[turn(0, 0, 800), turn(1, 900, 1500), turn(0, 3900, 5000)]);
    assert_eq!(by_speaker(&u), "Speaker 1: Hi.\nSpeaker 2: Yes.\nSpeaker 1: And then\n");
    // No cue spans two speakers; each shows until the next speaker's starts.
    assert_eq!(
      srt(&speaker_cues(&t.tokens, &[], &u, 6000, true)),
      "1\n00:00:00,000 --> 00:00:01,000\nHi.\n\n2\n00:00:01,000 --> 00:00:02,000\nYes.\n\n\
       3\n00:00:04,000 --> 00:00:05,200\nAnd then\n\n"
    );
    let rendered = json(&t, Some(&u));
    assert!(rendered.contains("\"piece\": \"▁Yes.\", \"start_ms\": 1000},"), "{rendered}");
    assert!(
      rendered.ends_with(
        "\"utterances\": [\n  {\"speaker\": 1, \"start_ms\": 0, \"end_ms\": 200, \"text\": \"Hi.\"},\
         \n  {\"speaker\": 2, \"start_ms\": 1000, \"end_ms\": 1200, \"text\": \"Yes.\"},\
         \n  {\"speaker\": 1, \"start_ms\": 4000, \"end_ms\": 4400, \"text\": \"And then\"}\n]}"
      ),
      "{rendered}"
    );
    // No turns at all: no speaker.
    let none = t.utterances(&[]);
    assert_eq!(by_speaker(&none), "Speaker ?: Hi. Yes. And then\n");
    assert!(json(&t, Some(&none)).contains("\"speaker\": null"));
    // OpenAI's diarized_json: consistent 1-based speaker tags, times in seconds.
    assert_eq!(
      diarized_json(&Diarized {
        overlap: None,
        text: &t.text,
        utterances: &u,
        events: &[],
        audio_ms: 6000,
        task: "transcribe",
        profiles: None,
        matches: None,
        proposed_associations: None,
        channel_selection: None,
        separation: None,
      }),
      "{\"task\": \"transcribe\", \"duration\": 6.0, \"text\": \"Hi. Yes. And then\", \
       \"segments\": [\
       \n  {\"type\": \"transcript.text.segment\", \"id\": \"seg_0\", \"start\": 0.0, \"end\": 0.2, \
       \"text\": \"Hi.\", \"speaker\": \"S1\"},\
       \n  {\"type\": \"transcript.text.segment\", \"id\": \"seg_1\", \"start\": 1.0, \"end\": 1.2, \
       \"text\": \"Yes.\", \"speaker\": \"S2\"},\
       \n  {\"type\": \"transcript.text.segment\", \"id\": \"seg_2\", \"start\": 4.0, \"end\": 4.4, \
       \"text\": \"And then\", \"speaker\": \"S1\"}\n]}"
    );
    assert!(
      diarized_json(&Diarized {
        overlap: None,
        text: &t.text,
        utterances: &none,
        events: &[],
        audio_ms: 6000,
        task: "transcribe",
        profiles: None,
        matches: None,
        proposed_associations: None,
        channel_selection: None,
        separation: None,
      })
      .contains("\"speaker\": \"S?\"")
    );
    assert!(
      diarized_json(&Diarized {
        overlap: None,
        text: "",
        utterances: &[],
        events: &[],
        audio_ms: 40,
        task: "transcribe",
        profiles: None,
        matches: None,
        proposed_associations: None,
        channel_selection: None,
        separation: None,
      })
      .ends_with("\"segments\": []}")
    );

    let pin = clusterer_pin();
    let empty = diarized_json(&Diarized {
      overlap: None,
      text: "",
      utterances: &[],
      events: &[],
      audio_ms: 40,
      task: "translate",
      profiles: Some(&[]),
      matches: None,
      proposed_associations: None,
      channel_selection: None,
      separation: None,
    });
    let empty: serde_json::Value = serde_json::from_str(&empty).unwrap();
    assert_eq!(empty["embedding_model"], pin.model);
    assert_eq!(empty["embedding_revision"], pin.revision);
    assert!(empty["speakers"].as_array().unwrap().is_empty());

    // Inline speaker profiles keep exact S<N> IDs and handle null embeddings/min_pair_cos.
    let mut p0 = wavo::SpeakerProfile::default();
    p0.id = 0;
    p0.speech_ms = 3000;
    p0.clean_ms = 2500;
    p0.merged_from = 2;
    p0.min_pair_cos = Some(0.665);
    p0.embedding = Some(vec![0.6, 0.8]);
    let mut p1 = wavo::SpeakerProfile::default();
    p1.id = 1;
    let mut m0 = wavo::SpeakerMember::default();
    m0.speech_ms = 3000;
    m0.clean_ms = 2500;
    m0.spans = vec![(0, 2500)];
    m0.embedding = Some(vec![0.6, 0.8]);
    p0.members = vec![m0];
    p1.speech_ms = 500;
    p1.merged_from = 1;
    let with_sp = diarized_json(&Diarized {
      overlap: None,
      text: &t.text,
      utterances: &u,
      events: &[],
      audio_ms: 6000,
      task: "transcribe",
      profiles: Some(&[p0, p1]),
      matches: None,
      proposed_associations: None,
      channel_selection: None,
      separation: None,
    });
    let parsed: serde_json::Value = serde_json::from_str(&with_sp).unwrap();
    assert_eq!(parsed["embedding_model"], pin.model);
    assert_eq!(parsed["embedding_revision"], pin.revision);
    assert!(
      with_sp.ends_with(
        "\"speakers\": [\
         \n  {\"id\": \"S1\", \"speech_ms\": 3000, \"clean_ms\": 2500, \"merged_from\": 2, \
         \"min_pair_cos\": 0.6650, \"embedding\": [0.600000, 0.800000], \"members\": [\
         {\"speech_ms\": 3000, \"clean_ms\": 2500, \"spans\": [[0.0, 2.5]], \"embedding\": [0.600000, 0.800000]}]},\
         \n  {\"id\": \"S2\", \"speech_ms\": 500, \"clean_ms\": 0, \"merged_from\": 1, \
         \"min_pair_cos\": null, \"embedding\": null, \"members\": []}\n]}"
      ),
      "{with_sp}"
    );

    // Acoustic events and speakers past 26 keep the same S<N> format.
    let mut ev = AcousticEvent::default();
    (ev.start_ms, ev.end_ms, ev.speaker, ev.label) = (500, 1200, Some(26), "laughter".into());
    t.events.push(ev);
    let rendered = json(&t, Some(&u));
    assert!(
      rendered.contains(
        "\"events\": [\n  {\"speaker\": 27, \"start_ms\": 500, \"end_ms\": 1200, \"label\": \"laughter\"}\n]"
      ),
      "{rendered}"
    );
    let diar = diarized_json(&Diarized {
      overlap: None,
      text: &t.text,
      utterances: &u,
      events: &t.events,
      audio_ms: 6000,
      task: "transcribe",
      profiles: None,
      matches: None,
      proposed_associations: None,
      channel_selection: None,
      separation: None,
    });
    assert!(
      diar.contains(
        "\"events\": [\n  {\"speaker\": \"S27\", \"start\": 0.5, \"end\": 1.2, \"label\": \"laughter\"}\n]"
      ),
      "{diar}"
    );
    assert_eq!(speaker_tag(Some(0)), "S1");
    assert_eq!(speaker_tag(Some(25)), "S26");
    assert_eq!(speaker_tag(Some(26)), "S27");
    assert_eq!(speaker_tag(None), "S?");

    // Whisper's: each to the next one's start, the last to the audio's end.
    let mut u = u;
    stretch(&mut u, 6000);
    let ends: Vec<u32> = u.iter().map(|u| u.end_ms).collect();
    assert_eq!(ends, [1000, 4000, 6000]);
  }

  #[test]
  fn turns_alone() {
    let t = [turn(0, 320, 2400), turn(1, 2000, 3_600_080)];
    assert_eq!(
      turns(&t, false),
      "00:00:00.320 --> 00:00:02.400  Speaker 1\n00:00:02.000 --> 01:00:00.080  Speaker 2\n"
    );
    assert_eq!(
      turns(&t, true),
      "{\"turns\": [\n  {\"speaker\": 1, \"start_ms\": 320, \"end_ms\": 2400},\
       \n  {\"speaker\": 2, \"start_ms\": 2000, \"end_ms\": 3600080}\n]}\n"
    );
    assert_eq!(turns(&[], true), "{\"turns\": []}\n");
  }

  #[test]
  fn untimed_fallback_utterance_renders_in_subtitles_and_json() {
    let mut t = Transcript::default();
    t.text = "Straddling utterance. Plain fallback.".into();
    t.tokens = tokens(&[("Straddling utterance.", 43_800)]);
    let mut rescued = Utterance::default();
    (rescued.speaker, rescued.start_ms, rescued.end_ms) = (Some(0), 43_800, 46_400);
    (rescued.text, rescued.tokens) = ("Straddling utterance.".into(), 0..1);
    let mut fallback = Utterance::default();
    (fallback.start_ms, fallback.end_ms) = (45_000, 95_000);
    (fallback.text, fallback.tokens) = ("Plain fallback.".into(), 1..1);
    t.utterances = vec![rescued, fallback];

    let cues = crate::subtitles::utterance_cues(&t.utterances);
    assert_eq!(
      srt(&cues),
      "1\n00:00:43,800 --> 00:00:46,400\nStraddling utterance.\n\n\
       2\n00:00:45,000 --> 00:01:35,000\nPlain fallback.\n\n"
    );
    assert_eq!(
      crate::subtitles::vtt(&cues),
      "WEBVTT\n\n00:00:43.800 --> 00:00:46.400\nStraddling utterance.\n\n\
       00:00:45.000 --> 00:01:35.000\nPlain fallback.\n\n"
    );
    let verbose = verbose_json(&t.text, &t.tokens, &cues, "en", 95_000, "transcribe", None);
    assert!(verbose.contains("\"text\": \"Plain fallback.\", \"tokens\": []"), "{verbose}");
    assert!(!verbose.contains("\"words\""), "{verbose}");
    let rendered = json(&t, Some(&t.utterances));
    assert!(
      rendered.contains(
        "{\"speaker\": null, \"start_ms\": 45000, \"end_ms\": 95000, \"text\": \"Plain fallback.\"}"
      ),
      "{rendered}"
    );
    assert_eq!(
      by_speaker(&t.utterances),
      "Speaker 1: Straddling utterance.\nSpeaker ?: Plain fallback.\n"
    );
  }

  #[test]
  fn diarized_json_renders_matches_and_proposed_updates() {
    let mut p0 = wavo::SpeakerProfile::default();
    p0.id = 0;
    p0.speech_ms = 5000;
    p0.clean_ms = 5000;
    p0.merged_from = 1;
    p0.embedding = Some(vec![1.0, 0.0, 0.0]);
    let mut p1 = wavo::SpeakerProfile::default();
    p1.id = 1;
    p1.speech_ms = 3000;
    p1.clean_ms = 3000;
    p1.merged_from = 1;
    p1.embedding = Some(vec![0.0, 0.0, 1.0]);

    let mut dict = wavo::VoiceDictionary::default();
    dict.embedding_model = "redimnet2-plus".into();
    dict.embedding_revision = "rev1".into();
    let mut v = wavo::KnownVoice::default();
    v.id = "v1".into();
    v.embedding = vec![0.96, 0.28, 0.0];
    dict.voices.push(v);
    let mut c = wavo::CharacterEntry::default();
    c.id = "c1".into();
    c.name = "Alice".into();
    dict.characters.push(c);
    let mut a = wavo::VoiceAssociation::default();
    a.voice_id = "v1".into();
    a.character_id = "c1".into();
    a.status = wavo::AssociationStatus::Confirmed;
    dict.associations.push(a);

    let matches = wavo::match_profiles(
      &[p0.clone(), p1.clone()],
      "redimnet2-plus",
      "rev1",
      &dict,
      &wavo::MatchOptions::default(),
    )
    .unwrap();
    let rendered = diarized_json(&Diarized {
      overlap: None,
      text: "hi",
      utterances: &[],
      events: &[],
      audio_ms: 8000,
      task: "transcribe",
      profiles: Some(&[p0, p1]),
      matches: Some(&matches),
      proposed_associations: None,
      channel_selection: None,
      separation: None,
    });
    let parsed: serde_json::Value = serde_json::from_str(&rendered).unwrap();
    assert_eq!(parsed["speakers"][0]["match"]["voice_id"], "v1");
    assert_eq!(parsed["speakers"][0]["match"]["character_id"], "c1");
    assert_eq!(parsed["speakers"][0]["match"]["name"], "Alice");
    assert_eq!(parsed["speakers"][0]["match"]["association_status"], "confirmed");
    assert_eq!(parsed["speakers"][0]["match"]["abstain_reason"], serde_json::Value::Null);
    assert_eq!(parsed["speakers"][1]["match"]["voice_id"], serde_json::Value::Null);
    assert_eq!(parsed["speakers"][1]["match"]["abstain_reason"], "below_threshold");
    assert_eq!(parsed["proposed_updates"].as_array().unwrap().len(), 1);
    assert_eq!(parsed["proposed_updates"][0]["speaker"], "S1");
    assert_eq!(parsed["proposed_updates"][0]["action"], "add_observation");
    assert_eq!(parsed["proposed_updates"][0]["reason"], "eligible");
    assert_eq!(wavo::EnrollReason::ShortCleanSpeech.as_str(), "short_clean_speech");
  }

  /// Exact byte-for-byte goldens for every response format rendered by `wavo serve`.
  #[test]
  fn serve_formats_golden() {
    let mut t = Transcript::default();
    t.text = "Hello world. Wait.".into();
    t.language = Some("en".into());
    t.tokens = tokens(&[("▁Hello", 0), ("▁world.", 300), ("▁Wait.", 1500)]);
    let u = t.utterances(&[turn(0, 0, 900), turn(1, 1400, 2200)]);
    let mut ev = AcousticEvent::default();
    (ev.start_ms, ev.end_ms, ev.speaker, ev.label) = (900, 1300, Some(0), "laughter".into());
    t.events.push(ev);

    let cues = speaker_cues(&t.tokens, &[], &u, 3000, true);
    assert_eq!(
      json(&t, None),
      "{\"text\": \"Hello world. Wait.\", \"language\": \"en\", \"tokens\": [\
       \n  {\"id\": 0, \"piece\": \"▁Hello\", \"start_ms\": 0},\
       \n  {\"id\": 1, \"piece\": \"▁world.\", \"start_ms\": 300},\
       \n  {\"id\": 2, \"piece\": \"▁Wait.\", \"start_ms\": 1500}\n], \
       \"events\": [\
       \n  {\"speaker\": 1, \"start_ms\": 900, \"end_ms\": 1300, \"label\": \"laughter\"}\n]}"
    );
    assert_eq!(
      json(&t, Some(&u)),
      "{\"text\": \"Hello world. Wait.\", \"language\": \"en\", \"tokens\": [\
       \n  {\"id\": 0, \"piece\": \"▁Hello\", \"start_ms\": 0},\
       \n  {\"id\": 1, \"piece\": \"▁world.\", \"start_ms\": 300},\
       \n  {\"id\": 2, \"piece\": \"▁Wait.\", \"start_ms\": 1500}\n], \
       \"utterances\": [\
       \n  {\"speaker\": 1, \"start_ms\": 0, \"end_ms\": 500, \"text\": \"Hello world.\"},\
       \n  {\"speaker\": 2, \"start_ms\": 1500, \"end_ms\": 1700, \"text\": \"Wait.\"}\n], \
       \"events\": [\
       \n  {\"speaker\": 1, \"start_ms\": 900, \"end_ms\": 1300, \"label\": \"laughter\"}\n]}"
    );
    assert_eq!(by_speaker(&u), "Speaker 1: Hello world.\nSpeaker 2: Wait.\n");
    assert_eq!(
      srt(&cues),
      "1\n00:00:00,000 --> 00:00:01,300\nHello world.\n\n\
       2\n00:00:01,500 --> 00:00:02,500\nWait.\n\n"
    );
    assert_eq!(
      crate::subtitles::vtt(&cues),
      "WEBVTT\n\n00:00:00.000 --> 00:00:01.300\nHello world.\n\n\
       00:00:01.500 --> 00:00:02.500\nWait.\n\n"
    );
    assert_eq!(
      verbose_json(&t.text, &t.tokens, &cues, "en", 3000, "transcribe", None),
      "{\"task\": \"transcribe\", \"language\": \"en\", \"duration\": 3.0, \
       \"text\": \"Hello world. Wait.\", \"segments\": [\
       \n  {\"id\": 0, \"seek\": 0, \"start\": 0.0, \"end\": 1.3, \"text\": \"Hello world.\", \
       \"tokens\": [0, 1], \"temperature\": 0.0},\
       \n  {\"id\": 1, \"seek\": 0, \"start\": 1.5, \"end\": 2.5, \"text\": \"Wait.\", \
       \"tokens\": [2], \"temperature\": 0.0}\n], \
       \"words\": [\
       \n  {\"word\": \"Hello\", \"start\": 0.0, \"end\": 0.3},\
       \n  {\"word\": \"world.\", \"start\": 0.3, \"end\": 1.3},\
       \n  {\"word\": \"Wait.\", \"start\": 1.5, \"end\": 2.5}\n]}"
    );
    assert_eq!(
      diarized_json(&Diarized {
        overlap: None,
        text: &t.text,
        utterances: &u,
        events: &t.events,
        audio_ms: 3000,
        task: "transcribe",
        profiles: None,
        matches: None,
        proposed_associations: None,
        channel_selection: None,
        separation: None,
      }),
      "{\"task\": \"transcribe\", \"duration\": 3.0, \"text\": \"Hello world. Wait.\", \
       \"segments\": [\
       \n  {\"type\": \"transcript.text.segment\", \"id\": \"seg_0\", \"start\": 0.0, \"end\": 0.5, \
       \"text\": \"Hello world.\", \"speaker\": \"S1\"},\
       \n  {\"type\": \"transcript.text.segment\", \"id\": \"seg_1\", \"start\": 1.5, \"end\": 1.7, \
       \"text\": \"Wait.\", \"speaker\": \"S2\"}\n], \
       \"events\": [\
       \n  {\"speaker\": \"S1\", \"start\": 0.9, \"end\": 1.3, \"label\": \"laughter\"}\n]}"
    );

    let pin = clusterer_pin();
    let mut p0 = wavo::SpeakerProfile::default();
    (p0.id, p0.speech_ms, p0.clean_ms, p0.merged_from) = (0, 5000, 4500, 1);
    p0.embedding = Some(vec![1.0, 0.0]);
    let mut p1 = wavo::SpeakerProfile::default();
    (p1.id, p1.speech_ms, p1.clean_ms, p1.merged_from) = (1, 800, 500, 1);
    let profiles = [p0, p1];
    assert_eq!(
      diarized_json(&Diarized {
        overlap: None,
        text: &t.text,
        utterances: &u,
        events: &t.events,
        audio_ms: 3000,
        task: "transcribe",
        profiles: Some(&profiles),
        matches: None,
        proposed_associations: None,
        channel_selection: None,
        separation: None,
      }),
      format!(
        "{{\"task\": \"transcribe\", \"duration\": 3.0, \"text\": \"Hello world. Wait.\", \
         \"segments\": [\
         \n  {{\"type\": \"transcript.text.segment\", \"id\": \"seg_0\", \"start\": 0.0, \"end\": 0.5, \
         \"text\": \"Hello world.\", \"speaker\": \"S1\"}},\
         \n  {{\"type\": \"transcript.text.segment\", \"id\": \"seg_1\", \"start\": 1.5, \"end\": 1.7, \
         \"text\": \"Wait.\", \"speaker\": \"S2\"}}\n], \
         \"events\": [\
         \n  {{\"speaker\": \"S1\", \"start\": 0.9, \"end\": 1.3, \"label\": \"laughter\"}}\n], \
         \"embedding_model\": \"{}\", \"embedding_revision\": \"{}\", \
         \"speakers\": [\
         \n  {{\"id\": \"S1\", \"speech_ms\": 5000, \"clean_ms\": 4500, \"merged_from\": 1, \
         \"min_pair_cos\": null, \"embedding\": [1.000000, 0.000000], \"members\": []}},\
         \n  {{\"id\": \"S2\", \"speech_ms\": 800, \"clean_ms\": 500, \"merged_from\": 1, \
         \"min_pair_cos\": null, \"embedding\": null, \"members\": []}}\n]}}",
        pin.model, pin.revision
      )
    );

    let mut dict = wavo::VoiceDictionary::default();
    dict.embedding_model = pin.model.into();
    dict.embedding_revision = pin.revision.into();
    let mut v = wavo::KnownVoice::default();
    (v.id, v.embedding) = ("v1".into(), vec![1.0, 0.0]);
    dict.voices.push(v);
    let mut c = wavo::CharacterEntry::default();
    (c.id, c.name) = ("c1".into(), "Alice".into());
    dict.characters.push(c);
    let mut a = wavo::VoiceAssociation::default();
    (a.voice_id, a.character_id, a.status) =
      ("v1".into(), "c1".into(), wavo::AssociationStatus::Confirmed);
    dict.associations.push(a);
    let validated = wavo::ValidatedDictionary::new(&dict, pin).unwrap();
    let matches = validated.match_profiles(&profiles, &wavo::MatchOptions::default()).unwrap();
    assert!(matches!(
      &matches[0].outcome,
      wavo::MatchOutcome::Matched { voice_id, .. } if voice_id == "v1"
    ));
    assert!(matches!(
      matches[1].outcome,
      wavo::MatchOutcome::Abstained { reason: wavo::AbstainReason::NoEmbedding, .. }
    ));
    assert_eq!(
      diarized_json(&Diarized {
        overlap: None,
        text: &t.text,
        utterances: &u,
        events: &t.events,
        audio_ms: 3000,
        task: "transcribe",
        profiles: Some(&profiles),
        matches: Some(&matches),
        proposed_associations: None,
        channel_selection: None,
        separation: None,
      }),
      format!(
        "{{\"task\": \"transcribe\", \"duration\": 3.0, \"text\": \"Hello world. Wait.\", \
         \"segments\": [\
         \n  {{\"type\": \"transcript.text.segment\", \"id\": \"seg_0\", \"start\": 0.0, \"end\": 0.5, \
         \"text\": \"Hello world.\", \"speaker\": \"S1\"}},\
         \n  {{\"type\": \"transcript.text.segment\", \"id\": \"seg_1\", \"start\": 1.5, \"end\": 1.7, \
         \"text\": \"Wait.\", \"speaker\": \"S2\"}}\n], \
         \"events\": [\
         \n  {{\"speaker\": \"S1\", \"start\": 0.9, \"end\": 1.3, \"label\": \"laughter\"}}\n], \
         \"embedding_model\": \"{}\", \"embedding_revision\": \"{}\", \
         \"speakers\": [\
         \n  {{\"id\": \"S1\", \"speech_ms\": 5000, \"clean_ms\": 4500, \"merged_from\": 1, \
         \"min_pair_cos\": null, \"embedding\": [1.000000, 0.000000], \"members\": [], \
         \"match\": {{\"voice_id\": \"v1\", \"cosine\": 1.0000, \"second_cosine\": null, \
         \"margin\": null, \"abstain_reason\": null, \"character_id\": \"c1\", \
         \"name\": \"Alice\", \"association_status\": \"confirmed\"}}}},\
         \n  {{\"id\": \"S2\", \"speech_ms\": 800, \"clean_ms\": 500, \"merged_from\": 1, \
         \"min_pair_cos\": null, \"embedding\": null, \"members\": [], \
         \"match\": {{\"voice_id\": null, \"cosine\": null, \"second_cosine\": null, \
         \"margin\": null, \"abstain_reason\": \"no_embedding\", \"character_id\": null, \
         \"name\": null, \"association_status\": null}}}}\n], \
         \"proposed_updates\": [\
         \n  {{\"speaker\": \"S1\", \"voice_id\": \"v1\", \"action\": \"add_observation\", \
         \"reason\": \"eligible\", \"clean_ms\": 4500, \"min_pair_cos\": null, \
         \"cosine\": 1.0000, \"margin\": null}}\n]}}",
        pin.model, pin.revision
      )
    );
  }

  #[test]
  fn channel_selection_json() {
    use crate::audio::{ChannelMode, ChannelSelection, FallbackReason, SelectedSource};

    let clean = ChannelSelection {
      mode: ChannelMode::AutoCenter,
      selected_source: SelectedSource::FrontCenter,
      fallback_reason: None,
      layout: "[FL,FR,FC]".into(),
      channel_count: 3,
      sample_rate: 48_000,
      fallback_windows: 0,
      fallback_spans: 0,
      whole_track_fallback: false,
    };
    let hybrid = ChannelSelection {
      mode: ChannelMode::AutoCenter,
      selected_source: SelectedSource::HybridCenterMix,
      fallback_reason: Some(FallbackReason::OffAxisDialogue),
      layout: "[FL,FR,FC,LFE1,SL,SR]".into(),
      channel_count: 6,
      sample_rate: 48_000,
      fallback_windows: 12,
      fallback_spans: 2,
      whole_track_fallback: false,
    };
    let whole = ChannelSelection {
      mode: ChannelMode::AutoCenter,
      selected_source: SelectedSource::Mix,
      fallback_reason: Some(FallbackReason::NoFrontCenter),
      layout: "[FL,FR]".into(),
      channel_count: 2,
      sample_rate: 44_100,
      fallback_windows: 0,
      fallback_spans: 0,
      whole_track_fallback: true,
    };

    let mut t = Transcript::default();
    (t.text, t.tokens) = ("Hi.".into(), tokens(&[("▁Hi.", 0)]));
    let timed_cues = cues(&t.tokens, &[], 1000, true);
    let untimed_cues = cues(&t.tokens, &[], 1000, false);

    // Omitted when None (default mix / center).
    let plain_v = verbose_json(&t.text, &t.tokens, &timed_cues, "en", 1000, "transcribe", None);
    let plain_d = diarized_json(&Diarized {
      overlap: None,
      text: &t.text,
      utterances: &[],
      events: &[],
      audio_ms: 1000,
      task: "transcribe",
      profiles: None,
      matches: None,
      proposed_associations: None,
      channel_selection: None,
      separation: None,
    });
    assert!(!plain_v.contains("channel_selection"), "{plain_v}");
    assert!(!plain_d.contains("channel_selection"), "{plain_d}");

    // verbose_json with words, without fallback.
    let v_clean: serde_json::Value = serde_json::from_str(&verbose_json(
      &t.text,
      &t.tokens,
      &timed_cues,
      "en",
      1000,
      "transcribe",
      Some(&clean),
    ))
    .unwrap();
    assert_eq!(
      v_clean["channel_selection"],
      serde_json::json!({
        "mode": "auto-center",
        "selected_source": "center",
        "fallback_reason": null,
        "fallback_windows": 0,
        "fallback_spans": 0,
        "whole_track_fallback": false,
      })
    );

    // verbose_json without words, with hybrid fallback.
    let v_hybrid: serde_json::Value = serde_json::from_str(&verbose_json(
      &t.text,
      &t.tokens,
      &untimed_cues,
      "en",
      1000,
      "translate",
      Some(&hybrid),
    ))
    .unwrap();
    assert!(v_hybrid.get("words").is_none());
    assert_eq!(
      v_hybrid["channel_selection"],
      serde_json::json!({
        "mode": "auto-center",
        "selected_source": "hybrid_center_mix",
        "fallback_reason": "off_axis_dialogue",
        "fallback_windows": 12,
        "fallback_spans": 2,
        "whole_track_fallback": false,
      })
    );

    // diarized_json without fallback.
    let d_clean: serde_json::Value = serde_json::from_str(&diarized_json(&Diarized {
      overlap: None,
      text: &t.text,
      utterances: &[],
      events: &[],
      audio_ms: 1000,
      task: "transcribe",
      profiles: None,
      matches: None,
      proposed_associations: None,
      channel_selection: Some(&clean),
      separation: None,
    }))
    .unwrap();
    assert_eq!(
      d_clean["channel_selection"],
      serde_json::json!({
        "mode": "auto-center",
        "selected_source": "center",
        "fallback_reason": null,
        "fallback_windows": 0,
        "fallback_spans": 0,
        "whole_track_fallback": false,
      })
    );

    // diarized_json with whole-track fallback.
    let d_whole: serde_json::Value = serde_json::from_str(&diarized_json(&Diarized {
      overlap: None,
      text: &t.text,
      utterances: &[],
      events: &[],
      audio_ms: 1000,
      task: "transcribe",
      profiles: None,
      matches: None,
      proposed_associations: None,
      channel_selection: Some(&whole),
      separation: None,
    }))
    .unwrap();
    assert_eq!(
      d_whole["channel_selection"],
      serde_json::json!({
        "mode": "auto-center",
        "selected_source": "mix",
        "fallback_reason": "no_front_center",
        "fallback_windows": 0,
        "fallback_spans": 0,
        "whole_track_fallback": true,
      })
    );
  }

  #[test]
  fn separation_json_and_coexistence() {
    use crate::audio::{ChannelMode, ChannelSelection, SelectedSource};

    let sel = ChannelSelection {
      mode: ChannelMode::AutoCenter,
      selected_source: SelectedSource::FrontCenter,
      fallback_reason: None,
      layout: "[FL,FR,FC]".into(),
      channel_count: 3,
      sample_rate: 48_000,
      fallback_windows: 0,
      fallback_spans: 0,
      whole_track_fallback: false,
    };
    let stats = stem_stats(&[vec![0.0; 10], vec![0.3; 10], vec![0.4; 10]]);
    assert!((stats.rms[0] - 0.0).abs() < 1e-6);
    assert!((stats.rms[1] - 0.3).abs() < 1e-6);
    assert!((stats.rms[2] - 0.4).abs() < 1e-6);
    assert!((stats.energy_share_pct[1] - 36.0).abs() < 1e-4);
    assert!((stats.energy_share_pct[2] - 64.0).abs() < 1e-4);

    let sep = SeparationMeta {
      model: "dbs-tiger-dnr-F16.gguf".into(),
      sample_rate: 44_100,
      duration_ms: 1234,
      stats,
    };

    let mut t = Transcript::default();
    (t.text, t.tokens) = ("Hi.".into(), tokens(&[("▁Hi.", 0)]));
    let timed_cues = cues(&t.tokens, &[], 1000, true);

    // Omitted when None.
    let plain_v = verbose_json_meta(
      &t.text,
      &t.tokens,
      &timed_cues,
      "en",
      1000,
      "transcribe",
      VerboseMeta::default(),
    );
    assert!(!plain_v.contains("\"separation\""), "{plain_v}");

    // verbose_json includes both channel_selection and separation when both are set.
    let v_both: serde_json::Value = serde_json::from_str(&verbose_json_meta(
      &t.text,
      &t.tokens,
      &timed_cues,
      "en",
      1000,
      "transcribe",
      VerboseMeta { channel_selection: Some(&sel), separation: Some(&sep) },
    ))
    .unwrap();
    assert_eq!(v_both["channel_selection"]["mode"], "auto-center");
    assert_eq!(v_both["separation"]["model"], "dbs-tiger-dnr-F16.gguf");
    assert_eq!(v_both["separation"]["sample_rate"], 44_100);
    assert_eq!(v_both["separation"]["duration_ms"], 1234);
    assert_eq!(v_both["separation"]["stems"], serde_json::json!(["music", "sfx", "speech"]));
    assert!((v_both["separation"]["music_rms"].as_f64().unwrap() - 0.0).abs() < 1e-6);
    assert!((v_both["separation"]["sfx_rms"].as_f64().unwrap() - 0.3).abs() < 1e-6);
    assert!((v_both["separation"]["speech_rms"].as_f64().unwrap() - 0.4).abs() < 1e-6);

    // diarized_json includes both channel_selection and separation cleanly.
    let d_both: serde_json::Value = serde_json::from_str(&diarized_json(&Diarized {
      overlap: None,
      text: &t.text,
      utterances: &[],
      events: &[],
      audio_ms: 1000,
      task: "transcribe",
      profiles: None,
      matches: None,
      proposed_associations: None,
      channel_selection: Some(&sel),
      separation: Some(&sep),
    }))
    .unwrap();
    assert_eq!(d_both["channel_selection"]["selected_source"], "center");
    assert_eq!(d_both["separation"]["model"], "dbs-tiger-dnr-F16.gguf");
    assert_eq!(d_both["separation"]["sample_rate"], 44_100);
    assert_eq!(d_both["separation"]["duration_ms"], 1234);
    assert_eq!(d_both["separation"]["stems"], serde_json::json!(["music", "sfx", "speech"]));
    assert!((d_both["separation"]["speech_rms"].as_f64().unwrap() - 0.4).abs() < 1e-6);
  }

  #[test]
  fn diarized_json_renders_and_omits_proposed_associations() {
    let pin = clusterer_pin();
    let mut p0 = wavo::SpeakerProfile::default();
    p0.id = 0;
    p0.speech_ms = 5000;
    p0.clean_ms = 5000;
    p0.merged_from = 1;
    p0.embedding = Some(vec![1.0, 0.0, 0.0]);
    let mut dict = wavo::VoiceDictionary::default();
    dict.embedding_model = pin.model.into();
    dict.embedding_revision = pin.revision.into();
    let mut v = wavo::KnownVoice::default();
    v.id = "v1".into();
    v.embedding = vec![0.96, 0.28, 0.0];
    dict.voices.push(v);
    let mut c = wavo::CharacterEntry::default();
    c.id = "c1".into();
    c.name = "Alice".into();
    c.aliases = vec!["Al".into()];
    dict.characters.push(c);

    let mut u = Utterance::default();
    u.speaker = Some(0);
    u.start_ms = 0;
    u.end_ms = 2000;
    u.text = "Hello, I'm Al.".into();
    let utts = vec![u];
    let validated = wavo::ValidatedDictionary::new(&dict, pin).unwrap();
    let matches =
      validated.match_profiles(std::slice::from_ref(&p0), &wavo::MatchOptions::default()).unwrap();
    let proposals = validated.propose_character_associations(&utts, &matches);

    let omitted = diarized_json(&Diarized {
      overlap: None,
      text: "Hello, I'm Al.",
      utterances: &utts,
      events: &[],
      audio_ms: 5000,
      task: "transcribe",
      profiles: Some(std::slice::from_ref(&p0)),
      matches: Some(&matches),
      proposed_associations: None,
      channel_selection: None,
      separation: None,
    });
    assert!(!omitted.contains("proposed_associations"), "{omitted}");

    let rendered = diarized_json(&Diarized {
      overlap: None,
      text: "Hello, I'm Al.",
      utterances: &utts,
      events: &[],
      audio_ms: 5000,
      task: "transcribe",
      profiles: Some(std::slice::from_ref(&p0)),
      matches: Some(&matches),
      proposed_associations: Some(&proposals),
      channel_selection: None,
      separation: None,
    });
    assert!(
      rendered.ends_with(
        "\"proposed_associations\": [\
         \n  {\"speaker\": \"S1\", \"voice_id\": \"v1\", \"character_id\": \"c1\", \
         \"character_name\": \"Alice\", \"confidence\": 0.85, \
         \"uncertainty\": \"single_self_intro\", \"evidence\": [\"self_intro:S1:seg_0\"]}\n]}"
      ),
      "{rendered}"
    );
    let parsed: serde_json::Value = serde_json::from_str(&rendered).unwrap();
    assert_eq!(parsed["proposed_associations"].as_array().unwrap().len(), 1);
    assert_eq!(parsed["segments"][0]["speaker"], "S1");
    assert_eq!(parsed["segments"][0]["text"], "Hello, I'm Al.");

    let empty = diarized_json(&Diarized {
      overlap: None,
      text: "Hello, I'm Al.",
      utterances: &utts,
      events: &[],
      audio_ms: 5000,
      task: "transcribe",
      profiles: Some(&[p0]),
      matches: Some(&matches),
      proposed_associations: Some(&[]),
      channel_selection: None,
      separation: None,
    });
    assert!(empty.ends_with("\"proposed_associations\": []}"), "{empty}");
  }
}
