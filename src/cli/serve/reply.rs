// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use super::slots::Loaded;
use super::speaker_context::{cluster_transcript, match_validated_profiles};
use super::transcribe::transcribe_pcm;
use super::{JSON, Reply, TEXT};
use crate::http::Res;
use crate::output::{self, quote};
use crate::subtitles;

/// Transcribes `pcm` with `m` into `format`, one of `FORMATS`; `diarized_json` (or `diarize`) by
/// the speakers of `turns` (or native speakers on MOSS). Callers validate `o.language` with
/// [`check_language`] first; for a model that detects among several languages itself (Parakeet v3
/// and ultra), the hint is cleared before calling `split::transcribe` so VAD and hotword setup run
/// only once.
#[allow(clippy::too_many_arguments)]
pub(super) fn reply(
  m: &Loaded,
  pcm: &[f32],
  o: &wavo::Options,
  segment_ms: Option<u32>,
  format: &str,
  diarize: bool,
  turns: Option<&[wavo::Turn]>,
  clusterer: Option<&wavo::SpeakerEmbedder>,
  include_embeddings: bool,
  speaker_context: Option<&wavo::ValidatedDictionary>,
) -> Res<Reply> {
  let (t, starts) = transcribe_pcm(m, pcm, o, segment_ms)?;
  finish_reply(
    m,
    t,
    &starts,
    pcm,
    o,
    format,
    diarize,
    turns,
    clusterer,
    include_embeddings,
    speaker_context,
  )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_reply(
  m: &Loaded,
  mut t: wavo::Transcript,
  starts: &[usize],
  pcm: &[f32],
  o: &wavo::Options,
  format: &str,
  diarize: bool,
  turns: Option<&[wavo::Turn]>,
  clusterer: Option<&wavo::SpeakerEmbedder>,
  include_embeddings: bool,
  speaker_context: Option<&wavo::ValidatedDictionary>,
) -> Res<Reply> {
  let (turns, profiles) = cluster_transcript(&mut t, pcm, turns, clusterer, include_embeddings)?;
  let matches = match_validated_profiles(speaker_context, profiles.as_deref())?;
  Ok(reply_transcript_with_matches(
    m,
    &t,
    starts,
    (pcm.len() / 16) as u32,
    format,
    diarize,
    turns,
    o,
    profiles.as_deref(),
    matches.as_deref(),
  ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reply_transcript(
  m: &Loaded,
  t: &wavo::Transcript,
  starts: &[usize],
  ms: u32,
  format: &str,
  diarize: bool,
  turns: Option<&[wavo::Turn]>,
  o: &wavo::Options,
) -> Reply {
  reply_transcript_with_profiles(m, t, starts, ms, format, diarize, turns, o, None)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reply_transcript_with_profiles(
  m: &Loaded,
  t: &wavo::Transcript,
  starts: &[usize],
  ms: u32,
  format: &str,
  diarize: bool,
  turns: Option<&[wavo::Turn]>,
  o: &wavo::Options,
  profiles: Option<&[wavo::SpeakerProfile]>,
) -> Reply {
  reply_transcript_with_matches(m, t, starts, ms, format, diarize, turns, o, profiles, None)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reply_transcript_with_matches(
  m: &Loaded,
  t: &wavo::Transcript,
  starts: &[usize],
  ms: u32,
  format: &str,
  diarize: bool,
  turns: Option<&[wavo::Turn]>,
  o: &wavo::Options,
  profiles: Option<&[wavo::SpeakerProfile]>,
  matches: Option<&[wavo::ProfileMatch]>,
) -> Reply {
  let speaker_utterances = || {
    let mut utterances = t.utterances(turns.unwrap_or_default());
    if !m.timed && !m.model.has_speakers() {
      output::stretch(&mut utterances, ms);
    }
    utterances
  };
  let cues = || {
    if m.model.has_speakers() && !t.utterances.is_empty() {
      subtitles::utterance_cues(&t.utterances)
    } else if diarize {
      let utterances = speaker_utterances();
      subtitles::speaker_cues(&t.tokens, starts, &utterances, ms, m.timed)
    } else {
      subtitles::cues(&t.tokens, starts, ms, m.timed)
    }
  };
  let (content_type, body) = match format {
    "json" if diarize => {
      let utterances = speaker_utterances();
      (JSON, output::json(t, Some(&utterances)) + "\n")
    }
    "json" => (JSON, format!("{{\"text\": {}}}\n", quote(&t.text))),
    "text" if diarize => {
      let utterances = speaker_utterances();
      let body = if utterances.is_empty() {
        format!("{}\n", t.text)
      } else {
        output::by_speaker(&utterances)
      };
      (TEXT, body)
    }
    "text" => (TEXT, format!("{}\n", t.text)),
    "srt" => (TEXT, subtitles::srt(&cues())),
    "vtt" => ("text/vtt; charset=utf-8", subtitles::vtt(&cues())),
    "diarized_json" => {
      let utterances = speaker_utterances();
      (
        JSON,
        output::diarized_json_with_matches(&t.text, &utterances, &t.events, ms, profiles, matches)
          + "\n",
      )
    }
    _ => {
      // The language the model wrote in, else the one asked for (Parakeet v3 doesn't say).
      let language = t.language.as_deref().or(o.language.as_deref());
      (JSON, output::verbose_json(t, &cues(), language.unwrap_or_default(), ms) + "\n")
    }
  };
  let note = format!("{}, {:.1} s of audio", m.info.name, ms as f64 / 1000.0);
  Reply { content_type, body, note }
}
