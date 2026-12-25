// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use super::options::{ResponseFormat, Speakers, Window};
use super::slots::Loaded;
use super::speaker_context::{cluster_transcript, match_validated_profiles};
use super::transcribe::transcribe_pcm;
use super::{JSON, Reply, TEXT};
use crate::http::Res;
use crate::output::{self, quote};
use crate::subtitles;

/// Transcribes `pcm` with `m` into `format`; `diarized_json` (or `diarize`) by the speakers of
/// `turns` (or native speakers on MOSS). Callers validate `o.language` with [`check_language`]
/// first; for a model that detects among several languages itself (Parakeet v3 and ultra), the
/// hint is cleared before calling `split::transcribe` so VAD and hotword setup run only once.
pub(super) fn reply(
  m: &Loaded,
  pcm: &[f32],
  o: &wavo::Options,
  window: Window,
  format: ResponseFormat,
  speakers: &Speakers,
  turns: Option<&[wavo::Turn]>,
) -> Res<Reply> {
  let (t, starts) = transcribe_pcm(m, pcm, o, window)?;
  finish_reply(m, t, &starts, pcm, o, format, speakers, turns)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_reply(
  m: &Loaded,
  mut t: wavo::Transcript,
  starts: &[usize],
  pcm: &[f32],
  o: &wavo::Options,
  format: ResponseFormat,
  speakers: &Speakers,
  turns: Option<&[wavo::Turn]>,
) -> Res<Reply> {
  let cluster = speakers.cluster();
  let (turns, profiles) = cluster_transcript(
    &mut t,
    pcm,
    turns,
    cluster.map(|c| c.embedder.as_ref()),
    cluster.is_some_and(|c| c.include_embeddings),
  )?;
  let matches =
    match_validated_profiles(cluster.and_then(|c| c.context.as_deref()), profiles.as_deref())?;
  Ok(reply_transcript_with_matches(
    m,
    &t,
    starts,
    (pcm.len() / 16) as u32,
    format,
    speakers.is_diarized(),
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
  format: ResponseFormat,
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
  format: ResponseFormat,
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
  format: ResponseFormat,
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
    ResponseFormat::Json if diarize => {
      let utterances = speaker_utterances();
      (JSON, output::json(t, Some(&utterances)) + "\n")
    }
    ResponseFormat::Json => (JSON, format!("{{\"text\": {}}}\n", quote(&t.text))),
    ResponseFormat::Text if diarize => {
      let utterances = speaker_utterances();
      let body = if utterances.is_empty() {
        format!("{}\n", t.text)
      } else {
        output::by_speaker(&utterances)
      };
      (TEXT, body)
    }
    ResponseFormat::Text => (TEXT, format!("{}\n", t.text)),
    ResponseFormat::Srt => (TEXT, subtitles::srt(&cues())),
    ResponseFormat::Vtt => ("text/vtt; charset=utf-8", subtitles::vtt(&cues())),
    ResponseFormat::DiarizedJson => {
      let utterances = speaker_utterances();
      (
        JSON,
        output::diarized_json_with_matches(&t.text, &utterances, &t.events, ms, profiles, matches)
          + "\n",
      )
    }
    ResponseFormat::VerboseJson => {
      // The language the model wrote in, else the one asked for (Parakeet v3 doesn't say).
      let language = t.language.as_deref().or(o.language.as_deref());
      (JSON, output::verbose_json(t, &cues(), language.unwrap_or_default(), ms) + "\n")
    }
  };
  let note = format!("{}, {:.1} s of audio", m.info.name, ms as f64 / 1000.0);
  Reply { content_type, body, note }
}
