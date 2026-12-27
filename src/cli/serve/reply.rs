// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use super::options::{ResponseFormat, Speakers, Window};
use super::slots::Loaded;
use super::speaker_context::{cluster_transcript, match_validated_profiles};
use super::transcribe::transcribe_pcm;
use super::{JSON, Reply, TEXT};
use crate::http::Res;
use crate::output::{self, Diarized, quote};
use crate::{audio, subtitles};

/// Translation output attached to a [`Report`] when rendering a translated response.
pub(super) struct Translation<'a> {
  pub(super) target: &'a str,
  pub(super) text: &'a str,
  pub(super) utterances: &'a [wavo::Utterance],
  pub(super) cues: &'a [subtitles::Cue],
  pub(super) cue_count: usize,
  pub(super) asr_ms: u128,
  pub(super) tr_ms: u128,
}

/// Inputs required to render any `wavo serve` transcription or translation response format.
pub(super) struct Report<'a> {
  pub(super) model: &'a Loaded,
  pub(super) transcript: wavo::Transcript,
  pub(super) overlap: Option<output::Overlap>,
  pub(super) starts: &'a [usize],
  pub(super) ms: u32,
  pub(super) options: &'a wavo::Options,
  pub(super) diarize: bool,
  pub(super) turns: Option<&'a [wavo::Turn]>,
  pub(super) profiles: Option<&'a [wavo::SpeakerProfile]>,
  pub(super) matches: Option<&'a [wavo::ProfileMatch]>,
  pub(super) speaker_context: Option<&'a wavo::ValidatedDictionary>,
  pub(super) channel_selection: Option<&'a audio::ChannelSelection>,
  pub(super) separation: Option<&'a output::SeparationMeta>,
  pub(super) translation: Option<Translation<'a>>,
}

impl<'a> Report<'a> {
  pub(super) fn new(
    model: &'a Loaded,
    transcript: wavo::Transcript,
    starts: &'a [usize],
    ms: u32,
    options: &'a wavo::Options,
  ) -> Self {
    Self {
      model,
      transcript,
      overlap: None,
      starts,
      ms,
      options,
      diarize: false,
      turns: None,
      profiles: None,
      matches: None,
      speaker_context: None,
      channel_selection: None,
      separation: None,
      translation: None,
    }
  }

  /// Renders this report in `format`, matching exhaustively on [`ResponseFormat`].
  pub(super) fn render(&self, format: ResponseFormat) -> Reply {
    let t = &self.transcript;
    let ms = self.ms;
    let speaker_utterances = || {
      let mut utterances = t.utterances(self.turns.unwrap_or_default());
      if !self.model.timed && !self.model.model.has_speakers() {
        output::stretch(&mut utterances, ms);
      }
      utterances
    };
    let cues = || {
      if self.model.model.has_speakers() && !t.utterances.is_empty() {
        subtitles::utterance_cues(&t.utterances)
      } else if self.diarize {
        let utterances = speaker_utterances();
        subtitles::speaker_cues(&t.tokens, self.starts, &utterances, ms, self.model.timed)
      } else {
        subtitles::cues(&t.tokens, self.starts, ms, self.model.timed)
      }
    };
    let tr = self.translation.as_ref();
    let (content_type, body) = match format {
      ResponseFormat::Json => match tr {
        Some(tr) => {
          let body =
            output::verbose_json(tr.text, &t.tokens, tr.cues, tr.target, ms, "translate", None)
              + "\n";
          (JSON, body)
        }
        None if self.diarize => {
          let utterances = speaker_utterances();
          (JSON, output::json(t, Some(&utterances)) + "\n")
        }
        None => (JSON, format!("{{\"text\": {}}}\n", quote(&t.text))),
      },
      ResponseFormat::Text => match tr {
        Some(tr) if self.diarize && !tr.utterances.is_empty() => {
          (TEXT, output::by_speaker(tr.utterances))
        }
        Some(tr) => (TEXT, format!("{}\n", tr.text)),
        None if self.diarize => {
          let utterances = speaker_utterances();
          let body = if utterances.is_empty() {
            format!("{}\n", t.text)
          } else {
            output::by_speaker(&utterances)
          };
          (TEXT, body)
        }
        None => (TEXT, format!("{}\n", t.text)),
      },
      ResponseFormat::Srt => {
        let body = match tr {
          Some(tr) => subtitles::srt(tr.cues),
          None => subtitles::srt(&cues()),
        };
        (TEXT, body)
      }
      ResponseFormat::Vtt => {
        let body = match tr {
          Some(tr) => subtitles::vtt(tr.cues),
          None => subtitles::vtt(&cues()),
        };
        ("text/vtt; charset=utf-8", body)
      }
      ResponseFormat::DiarizedJson => {
        let owned_utterances;
        let (text, utterances, task) = match tr {
          Some(tr) => (tr.text, tr.utterances, "translate"),
          None => {
            owned_utterances = speaker_utterances();
            (t.text.as_str(), owned_utterances.as_slice(), "transcribe")
          }
        };
        let proposals = match (tr, self.speaker_context, self.matches) {
          (None, Some(dict), Some(ms)) => Some(dict.propose_character_associations(utterances, ms)),
          _ => None,
        };
        let body = output::diarized_json(&Diarized {
          overlap: self.overlap.as_ref(),
          text,
          utterances,
          events: &t.events,
          audio_ms: ms,
          task,
          profiles: self.profiles,
          matches: self.matches,
          proposed_associations: proposals.as_deref(),
          channel_selection: self.channel_selection,
          separation: self.separation,
        }) + "\n";
        (JSON, body)
      }
      ResponseFormat::VerboseJson => {
        let meta = output::VerboseMeta {
          channel_selection: self.channel_selection,
          separation: self.separation,
        };
        let body = match tr {
          Some(tr) => {
            output::verbose_json_meta(tr.text, &t.tokens, tr.cues, tr.target, ms, "translate", meta)
              + "\n"
          }
          None => {
            // The language the model wrote in, else the one asked for (Parakeet v3 doesn't say).
            let language =
              t.language.as_deref().or(self.options.language.as_deref()).unwrap_or_default();
            output::verbose_json_meta(&t.text, &t.tokens, &cues(), language, ms, "transcribe", meta)
              + "\n"
          }
        };
        (JSON, body)
      }
    };
    let note = match tr {
      Some(tr) => format!(
        "{} -> {}, {:.1} s of audio ({} cues: asr {} ms, translate {} ms)",
        self.model.info.name,
        tr.target,
        ms as f64 / 1000.0,
        tr.cue_count,
        tr.asr_ms,
        tr.tr_ms
      ),
      None => format!("{}, {:.1} s of audio", self.model.info.name, ms as f64 / 1000.0),
    };
    Reply { content_type, body, note }
  }
}

/// Transcribes `pcm` with `m` into `format`; `diarized_json` (or `diarize`) by native speakers.
/// Callers validate `o.language` with [`super::route::check_language`] first; for a model that
/// detects among several languages itself (Parakeet v3 and ultra), the hint is cleared before
/// calling `split::transcribe` so VAD and hotword setup run only once.
pub(super) fn reply(
  m: &Loaded,
  pcm: &[f32],
  o: &wavo::Options,
  window: Window,
  format: ResponseFormat,
  speakers: &Speakers,
  channel_selection: Option<&audio::ChannelSelection>,
) -> Res<Reply> {
  let (t, starts) = transcribe_pcm(m, pcm, o, window)?;
  let report =
    Report { channel_selection, ..Report::new(m, t, &starts, (pcm.len() / 16) as u32, o) };
  finish_reply(report, pcm, format, speakers)
}

/// Runs optional speaker clustering and voice-profile matching on `report`, then renders it.
pub(super) fn finish_reply(
  mut report: Report<'_>,
  pcm: &[f32],
  format: ResponseFormat,
  speakers: &Speakers,
) -> Res<Reply> {
  let cluster = speakers.cluster();
  let (turns, profiles) = cluster_transcript(
    &mut report.transcript,
    pcm,
    report.turns,
    cluster.map(|c| c.embedder.as_ref()),
    cluster.is_some_and(|c| c.include_embeddings),
  )?;
  let speaker_context = cluster.and_then(|c| c.context.as_deref());
  let matches = match_validated_profiles(speaker_context, profiles.as_deref())?;
  let finished = Report {
    diarize: speakers.is_diarized(),
    turns,
    profiles: profiles.as_deref(),
    matches: matches.as_deref(),
    speaker_context,
    ..report
  };
  Ok(finished.render(format))
}
