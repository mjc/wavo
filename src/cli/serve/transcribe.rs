// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::borrow::Cow;
use std::io::{BufRead, Write};
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use wavo::hub::{self, Hub};

use super::batch::{ClipJob, SHORT_MAX};
use super::options::{
  ResponseFormat, SecondPass, SpeakerCluster, Speakers, TranscribeRequest, Window, extension,
  parse_channel, parse_form_channel, parse_form_separate, query_value, resolve_channel,
  resolve_separate, stream_options, upload_needs_full_audio,
};
use super::recovery::record;
use super::reply::{Report, finish_reply};
use super::route::Route;
use super::slots::{Loaded, load_translator_in};
use super::speaker_context::{
  check_speaker_context_opts, cluster_transcript_reservoir, match_validated_profiles,
  validate_speaker_context,
};
use super::translate::{TranslateJob, TranslateSpec, reply_translate, reply_translate_report};
use super::upload::{
  FormAudio, decode_selected_channel_prefixed, extend_capped, stream_audio_at_rate,
  stream_audio_into, stream_form_audio_at_rate, stream_form_audio_into,
};
use super::{
  MAX_BODY, MAX_SPEAKER_CONTEXT, Reply, SPEAKER_CONTEXT_FIELD, Server, Used, not_downloaded,
};
use crate::http::{self, Fail, Head, Res, fail};
use crate::{audio, output, split, translate};

/// Input sample rate expected by DBS-TIGER soundtrack separation uploads.
pub(super) const SEPARATION_SAMPLE_RATE: usize = 44_100;
/// Maximum pre-file bytes allowed when `MAX_BODY` is deferred for a qualifying multichannel stream.
pub(super) const MAX_PRE_FILE_BYTES: u64 = 8 << 20;
/// Maximum explicit `window_ms` eligible for unbounded multichannel streaming.
pub(super) const MAX_STREAM_WINDOW_MS: u32 = 300_000;

/// Returns the parsed `Content-Length` when the request uses a known length (not chunked).
pub(super) fn known_content_length(head: &Head) -> Option<u64> {
  let encoding = head.header("transfer-encoding").map(str::to_ascii_lowercase);
  if encoding.is_some_and(|e| e.ends_with("chunked")) {
    return None;
  }
  head.header("content-length")?.trim().parse::<u64>().ok()
}

/// Returns true when the request carries a `multipart/form-data` content type.
pub(super) fn is_multipart_form(head: &Head) -> bool {
  head
    .header("content-type")
    .and_then(|ct| ct.split(';').next())
    .is_some_and(|kind| kind.trim().eq_ignore_ascii_case("multipart/form-data"))
}

/// Maps a streaming multichannel WAV error: spool I/O failures are HTTP 500; input/EOF errors 400.
fn stream_multi_error(e: anyhow::Error) -> Fail {
  if e.downcast_ref::<audio::SpoolError>().is_some() {
    fail(500, format!("buffering audio channel candidates: {e:#}"))
  } else {
    fail(400, format!("reading the audio: {e:#}"))
  }
}

fn check_parakeet_recovery(model: &Loaded, options: &wavo::Options) -> Res<()> {
  if options.parakeet_recovery {
    if !model.model._supports_parakeet_recovery() {
      return Err(fail(400, "parakeet_recovery requires parakeet-ultra"));
    }
    if !options.hotwords.is_empty() {
      return Err(fail(400, "parakeet_recovery requires empty hotwords"));
    }
  }
  Ok(())
}

fn check_recovery_model(model: &Loaded, pass: SecondPass) -> Res<()> {
  if model.info.family != "MOSS" {
    return Err(fail(400, format!("{} requires a MOSS model", pass.field())));
  }
  Ok(())
}

fn body_too_large() -> Fail {
  fail(413, format!("the body is over {} MB", MAX_BODY >> 20))
}

/// Pure static eligibility check for the unbounded multichannel PCM16 LE 16 kHz WAV streaming
/// path: `channel=center|auto-center`, any speech model and language, no VAD/whole-window/sep,
/// and native speakers whenever diarization or speaker clustering is requested.
pub(super) fn multichannel_stream_eligible_for(
  pre: &TranscribeRequest,
  effective_channel: audio::ChannelMode,
  routed: Option<&wavo::hub::ModelInfo>,
) -> bool {
  if !matches!(effective_channel, audio::ChannelMode::Center | audio::ChannelMode::AutoCenter)
    || pre.separate
    || pre.vad
    || pre.stream_true
  {
    return false;
  }
  match pre.window {
    Window::Whole => return false,
    Window::Ms(ms) if ms.get() > MAX_STREAM_WINDOW_MS => return false,
    Window::Auto | Window::Ms(_) => {}
  }
  let diarize = pre.speakers.is_diarized();
  let needs_native_speakers =
    diarize || pre.speakers.include_embeddings() || pre.speakers.speaker_context().is_some();
  routed.is_some_and(|info| !needs_native_speakers || info.speakers())
}

/// Resolves `separate` after all multipart fields arrived, rejecting values that disagree with
/// how the upload was already streamed/buffered.
pub(super) fn check_final_separate(
  query: Option<bool>,
  fields: &[(String, Vec<u8>)],
  used_separate: bool,
) -> Res<bool> {
  let final_separate = resolve_separate(query, parse_form_separate(fields)?)?;
  if final_separate != used_separate {
    return Err(fail(
      400,
      "separate must be in the query or before file when the audio is streamed",
    ));
  }
  Ok(final_separate)
}

/// Separates 44.1 kHz mono `pcm` into `[music, sfx, speech]`, logs compact stem stats (no
/// dialogue text), resamples speech to 16 kHz, and returns the speech stem with JSON metadata.
pub(super) fn separate_pcm(
  separator: &wavo::Separator,
  model_name: &str,
  pcm: Vec<f32>,
) -> Res<(Vec<f32>, output::SeparationMeta)> {
  let sep_rate = separator.sample_rate();
  let input = if sep_rate == SEPARATION_SAMPLE_RATE {
    pcm
  } else {
    let resampled = audio::resample_mono(&pcm, SEPARATION_SAMPLE_RATE, sep_rate)
      .map_err(|e| fail(500, format!("resampling for separation: {e:#}")))?;
    drop(pcm);
    resampled
  };
  let t0 = Instant::now();
  let stems = separator.separate(&input);
  let sep_ms = t0.elapsed().as_secs_f64() * 1e3;
  drop(input);
  eprintln!("{}", output::separation_summary(&stems, sep_ms, separator.device()));
  let stats = output::stem_stats(&stems);
  let [music, sfx, speech] = stems;
  drop((music, sfx));
  let speech = audio::resample_mono(&speech, sep_rate, 16_000)
    .map_err(|e| fail(500, format!("resampling separated speech: {e:#}")))?;
  let meta = output::SeparationMeta {
    model: model_name.to_string(),
    sample_rate: sep_rate,
    duration_ms: sep_ms.round() as u64,
    stats,
  };
  Ok((speech, meta))
}

/// Runs speaker diarization on `pcm` and logs turn count, audio duration, and elapsed time.
pub(super) fn diarize_pcm(
  speakers: Option<&wavo::Diarizer>,
  pcm: &[f32],
) -> Res<Option<Vec<wavo::Turn>>> {
  let Some(s) = speakers else { return Ok(None) };
  let t0 = Instant::now();
  let turns = s.diarize(pcm).map_err(|e| fail(500, format!("diarizing: {e}")))?;
  eprintln!(
    "diarize {} turns ({:.1} s of audio, {} ms)",
    turns.len(),
    pcm.len() as f64 / 16_000.0,
    t0.elapsed().as_millis()
  );
  Ok(Some(turns))
}

/// `pcm` through [`split::transcribe`], with `window` as the piece length.
pub(super) fn transcribe_pcm(
  m: &Loaded,
  pcm: &[f32],
  o: &wavo::Options,
  window: Window,
) -> Res<(wavo::Transcript, Vec<usize>)> {
  let segment_ms = window.segment_ms();
  let transcript = if o.language.is_some() && !m.model.takes_language() {
    let mut o = o.clone();
    o.language = None;
    split::transcribe(&m.model, pcm, segment_ms, &o, |_, _| ())
  } else {
    split::transcribe(&m.model, pcm, segment_ms, o, |_, _| ())
  };
  transcript.map_err(transcribe_error)
}

/// A transcription error as an HTTP failure: 400 for a bad request, else 500.
pub(super) fn transcribe_error(e: wavo::Error) -> Fail {
  match e {
    wavo::Error::Language(_) | wavo::Error::AudioTooLong { .. } => fail(400, e.to_string()),
    e => fail(500, format!("transcribing: {e}")),
  }
}

/// A transcription computed while its upload streamed.
pub(super) struct Rolled<M = Arc<Loaded>> {
  pub(super) model: M,
  pub(super) transcript: wavo::Transcript,
  pub(super) starts: Vec<usize>,
  pub(super) total: usize,
  pub(super) used: Used,
  pub(super) reservoir: Option<wavo::SpanReservoir>,
  pub(super) stream_context: Option<Arc<wavo::ValidatedDictionary>>,
  pub(super) channel_selection: Option<audio::ChannelSelection>,
}

/// Decision returned when a buffered upload reaches its window cap and attempts to stream.
pub(super) enum UploadStart<M = Arc<Loaded>, S = wavo::Stream> {
  /// Rolling transcription started; model, stream, settings, and context travel together.
  Stream { model: M, stream: S, used: Used, stream_context: Option<Arc<wavo::ValidatedDictionary>> },
  /// Streaming is not possible for this request; keep buffering the full PCM.
  Buffer(Option<Arc<wavo::ValidatedDictionary>>),
}

/// Explicit state machine for a multipart audio upload in `POST /v1/audio/transcriptions`.
pub(super) enum Upload<M = Arc<Loaded>, S = wavo::Stream> {
  /// Buffering decoded mono PCM before deciding whether to start a rolling stream.
  Buffering {
    pending: Vec<f32>,
    /// Sample cap before calling `start`; `None` once streaming is ruled out for this upload.
    cap: Option<usize>,
    stream_context: Option<Arc<wavo::ValidatedDictionary>>,
  },
  /// Rolling transcription is active; model, stream, and settings always exist together.
  Rolling {
    model: M,
    stream: S,
    used: Used,
    stream_context: Option<Arc<wavo::ValidatedDictionary>>,
  },
  /// Channel selection requires decoding the whole interleaved file before inference.
  WholeFile { pcm: Vec<f32>, channel_selection: Option<audio::ChannelSelection> },
  /// Terminal error state; drops any prior buffers, stream, or model immediately.
  Failed(Fail),
}

/// Completed outcome of a multipart upload after the `file` part finishes.
pub(super) enum FinishedUpload<M = Arc<Loaded>> {
  Buffered {
    pcm: Vec<f32>,
    stream_context: Option<Arc<wavo::ValidatedDictionary>>,
    channel_selection: Option<audio::ChannelSelection>,
  },
  Rolled(Box<Rolled<M>>),
}

impl<M, S> Upload<M, S> {
  pub(super) fn buffering(cap: Option<usize>) -> Self {
    Self::buffering_with_context(cap, None)
  }

  pub(super) fn buffering_with_context(
    cap: Option<usize>,
    stream_context: Option<Arc<wavo::ValidatedDictionary>>,
  ) -> Self {
    Self::Buffering { pending: Vec::new(), cap, stream_context }
  }

  pub(super) fn whole_file(
    pcm: Vec<f32>,
    channel_selection: Option<audio::ChannelSelection>,
  ) -> Self {
    Self::WholeFile { pcm, channel_selection }
  }

  /// Accepts the next decoded PCM chunk, transitioning `Buffering -> Rolling` once `cap` is
  /// exceeded (or `-> Failed` on error, dropping prior buffers/model/stream immediately).
  pub(super) fn push(
    &mut self,
    samples: &[f32],
    start: impl FnOnce() -> Res<UploadStart<M, S>>,
    push_owned: impl FnOnce(&M, &mut S, Vec<f32>) -> Res<()>,
    push_chunk: impl FnOnce(&M, &mut S, &[f32]) -> Res<()>,
  ) -> ControlFlow<()> {
    match self {
      Self::WholeFile { pcm, .. } => {
        pcm.extend_from_slice(samples);
        ControlFlow::Continue(())
      }
      Self::Failed(_) => ControlFlow::Break(()),
      Self::Rolling { model, stream, .. } => {
        if let Err(e) = push_chunk(model, stream, samples) {
          *self = Self::Failed(e);
          return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
      }
      Self::Buffering { pending, cap, stream_context } => {
        let Some(limit) = *cap else {
          pending.extend_from_slice(samples);
          return ControlFlow::Continue(());
        };
        if pending.len().saturating_add(samples.len()) <= limit {
          extend_capped(pending, samples, Some(limit));
          return ControlFlow::Continue(());
        }
        // Past two windows: call `start` first and move `pending` into the stream before
        // appending `samples` so the staging buffer never doubles to 2x `limit`.
        match start() {
          Ok(UploadStart::Stream { model, mut stream, used, stream_context: ctx }) => {
            let taken = std::mem::take(pending);
            if let Err(e) = push_owned(&model, &mut stream, taken) {
              *self = Self::Failed(e);
              return ControlFlow::Break(());
            }
            if let Err(e) = push_chunk(&model, &mut stream, samples) {
              *self = Self::Failed(e);
              return ControlFlow::Break(());
            }
            *self = Self::Rolling { model, stream, used, stream_context: ctx };
            ControlFlow::Continue(())
          }
          Ok(UploadStart::Buffer(ctx)) => {
            if ctx.is_some() {
              *stream_context = ctx;
            }
            *cap = None;
            pending.extend_from_slice(samples);
            ControlFlow::Continue(())
          }
          Err(e) => {
            *self = Self::Failed(e);
            ControlFlow::Break(())
          }
        }
      }
    }
  }

  /// Finalizes the upload once the `file` part ends, running `finish_stream` only for `Rolling`.
  pub(super) fn finish(
    self,
    finish_stream: impl FnOnce(
      &M,
      S,
    ) -> Res<(
      wavo::Transcript,
      Vec<usize>,
      usize,
      Option<wavo::SpanReservoir>,
    )>,
  ) -> Res<FinishedUpload<M>> {
    match self {
      Self::Buffering { pending, stream_context, .. } => {
        Ok(FinishedUpload::Buffered { pcm: pending, stream_context, channel_selection: None })
      }
      Self::WholeFile { pcm, channel_selection } => {
        Ok(FinishedUpload::Buffered { pcm, stream_context: None, channel_selection })
      }
      Self::Rolling { model, stream, used, stream_context } => {
        let (transcript, starts, total, reservoir) = finish_stream(&model, stream)?;
        Ok(FinishedUpload::Rolled(Box::new(Rolled {
          model,
          transcript,
          starts,
          total,
          used,
          reservoir,
          stream_context,
          channel_selection: None,
        })))
      }
      Self::Failed(e) => Err(e),
    }
  }
}

/// Window, format, and speaker configuration for a buffered `run_short` call.
struct ShortConfig {
  window: Window,
  format: ResponseFormat,
  second_pass: Option<SecondPass>,
  speakers: Speakers,
  channel_selection: Option<audio::ChannelSelection>,
  separator: Option<(Arc<wavo::Separator>, Cow<'static, str>)>,
}

/// Metadata and finalized upload state returned by the multipart `file` callback.
struct FileOutcome {
  upload: FinishedUpload,
  pre: Option<TranscribeRequest>,
  pre_field_count: usize,
  used_channel: audio::ChannelMode,
  used_separate: bool,
  embeddings_before_file: bool,
  context_before_file: bool,
}

/// Reuses an already-validated `speaker_context` dictionary from streaming, or validates `raw`.
fn resolve_speaker_context(
  raw: Option<&str>,
  existing: Option<Arc<wavo::ValidatedDictionary>>,
) -> Res<Option<Arc<wavo::ValidatedDictionary>>> {
  match raw {
    Some(raw) => match existing {
      Some(dict) => Ok(Some(dict)),
      None => Ok(Some(Arc::new(validate_speaker_context(
        raw,
        output::clusterer_pin(),
        wavo::_SPEAKER_EMB_DIM,
      )?))),
    },
    None => Ok(None),
  }
}

impl Server {
  /// `POST /v1/audio/transcriptions` with OpenAI's form: `file`, `model`, `language`,
  /// `response_format`, and wavo's `hotwords`, which replace `--hotwords`, `clean`, `vad`,
  /// `diarize`, `window_ms` (or `segment` in seconds; `0` runs one pass), optional `channel`
  /// (`mix|center|auto-center`, via query param or form field), and optional `separate`
  /// (`true|false`, via query param or form field). The rest is ignored,
  /// `prompt` too: free text for Whisper, split into terms it would boost arbitrary words.
  pub(super) fn transcribe_with_deadline(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
    unlimited: Option<&AtomicBool>,
  ) -> Res<Reply> {
    let _upload = self.acquire_upload()?;
    let defaults = self.request_defaults();
    let query_channel = http::query(&head.query, "channel")
      .filter(|v| !v.is_empty())
      .map(|v| parse_channel(Some(v)))
      .transpose()?;
    let query_separate =
      super::options::parse_bool("separate", http::query(&head.query, "separate"))?;
    if query_separate == Some(true) {
      self.ensure_separator_configured()?;
    }
    let content_length = known_content_length(head);
    let over_max_body = content_length.is_some_and(|n| n > MAX_BODY as u64);
    let may_stream_multi = content_length.is_some()
      && is_multipart_form(head)
      && query_separate != Some(true)
      && query_channel != Some(audio::ChannelMode::Mix);
    if over_max_body && is_multipart_form(head) && !may_stream_multi {
      return Err(body_too_large());
    }
    let body_limit = if may_stream_multi && over_max_body { None } else { Some(MAX_BODY as u64) };
    let pre_file_limit = body_limit.is_none().then_some(MAX_PRE_FILE_BYTES);
    let mut fields = Vec::new();

    let limits = http::MultipartLimits {
      body: body_limit,
      pre_file: pre_file_limit,
      file_field: "file",
      fields: &[(SPEAKER_CONTEXT_FIELD, MAX_SPEAKER_CONTEXT)],
    };
    let mut recording = None;
    let found = http::multipart_stream_with_limits(
      r,
      w,
      head,
      limits,
      &mut fields,
      |filename, reader, seen| {
        let embeddings_before_file = seen.iter().any(|(name, _)| name == "include_embeddings");
        let context_before_file = seen.iter().any(|(name, _)| name == SPEAKER_CONTEXT_FIELD);
        let ext = extension(filename);
        let pre_channel = parse_form_channel(seen)?;
        let effective_channel = resolve_channel(query_channel, pre_channel)?;
        let pre_separate = parse_form_separate(seen)?;
        let effective_separate = resolve_separate(query_separate, pre_separate)?;
        if effective_separate {
          self.ensure_separator_configured()?;
        }
        let target_rate = if effective_separate { SEPARATION_SAMPLE_RATE } else { 16_000 };
        let multi_channel_mode =
          matches!(effective_channel, audio::ChannelMode::Center | audio::ChannelMode::AutoCenter)
            && !effective_separate;
        let mut multi_selection: Option<audio::ChannelSelection> = None;
        let (upload, pre, pre_field_count) = if multi_channel_mode && may_stream_multi {
          let pre = TranscribeRequest::from_form_pre_file(seen, defaults)?;
          if !self.multichannel_stream_eligible(&pre, effective_channel) {
            if over_max_body {
              return Err(body_too_large());
            }
            let (pcm, selection) =
              stream_audio_at_rate(reader, ext, false, effective_channel, target_rate)?;
            (Upload::whole_file(pcm, selection), None, 0)
          } else {
            let mut prefix = Vec::new();
            match audio::probe_wav_pcm16_multi(reader, &mut prefix) {
              None if over_max_body => return Err(body_too_large()),
              None => {
                let selected = decode_selected_channel_prefixed(
                  prefix,
                  reader,
                  ext,
                  effective_channel,
                  target_rate,
                )?;
                let selection = (effective_channel == audio::ChannelMode::AutoCenter)
                  .then_some(selected.selection);
                (Upload::whole_file(selected.pcm, selection), None, 0)
              }
              Some(wav_header) => {
                if over_max_body {
                  pre.finalize_form(embeddings_before_file, context_before_file)?;
                  reader.require_file_last();
                  if let Some(flag) = unlimited {
                    flag.store(true, Ordering::Relaxed);
                  }
                }
                let validated_ctx = self.validate_pre_file_context(&pre)?;
                let wants_cluster = pre.speakers.is_diarized()
                  && (self.cluster_default
                    || pre.speakers.include_embeddings()
                    || validated_ctx.is_some());
                if wants_cluster {
                  let _ = self.clusterer()?;
                }
                let cap = self.buffer_cap_for(&pre, true)?;
                let mut upload = Upload::buffering_with_context(cap, validated_ctx.clone());
                let sel = audio::stream_wav_pcm16_multi(
                  reader,
                  &wav_header,
                  content_length,
                  effective_channel,
                  |decision| {
                    if effective_channel == audio::ChannelMode::AutoCenter
                      && let Some(note) = decision.fallback_note()
                    {
                      eprintln!("channel {note}");
                    }
                  },
                  &mut |samples| {
                    self.push_upload(
                      &mut upload,
                      &mut recording,
                      samples,
                      &pre,
                      true,
                      &validated_ctx,
                    )
                  },
                )
                .map_err(stream_multi_error)?;
                if effective_channel == audio::ChannelMode::AutoCenter {
                  multi_selection = Some(sel);
                }
                (upload, Some(pre), seen.len())
              }
            }
          }
        } else if effective_channel != audio::ChannelMode::Mix || effective_separate {
          if over_max_body {
            return Err(body_too_large());
          }
          // Channel selection and soundtrack separation both need the full track before inference.
          let (pcm, selection) =
            stream_audio_at_rate(reader, ext, false, effective_channel, target_rate)?;
          (Upload::whole_file(pcm, selection), None, 0)
        } else {
          if over_max_body {
            return Err(body_too_large());
          }
          let pre = TranscribeRequest::from_form_pre_file(seen, defaults)?;
          let cap = self.buffer_cap_for(&pre, false)?;
          let mut upload = Upload::buffering(cap);
          stream_audio_into(reader, ext, false, effective_channel, &mut |samples| {
            self.push_upload(&mut upload, &mut recording, samples, &pre, false, &None)
          })?;
          (upload, Some(pre), seen.len())
        };
        let mut upload = upload.finish(|model, stream| {
          let total = stream.total_samples();
          let (transcript, starts, reservoir) =
            stream._finish_with_reservoir(&model.model).map_err(transcribe_error)?;
          Ok((transcript, starts, total, reservoir))
        })?;
        if let Some(sel) = multi_selection {
          match &mut upload {
            FinishedUpload::Buffered { channel_selection, .. } => *channel_selection = Some(sel),
            FinishedUpload::Rolled(rolled) => rolled.channel_selection = Some(sel),
          }
        }
        Ok(FileOutcome {
          upload,
          pre,
          pre_field_count,
          used_channel: effective_channel,
          used_separate: effective_separate,
          embeddings_before_file,
          context_before_file,
        })
      },
    )?;
    let Some(outcome) = found else {
      if over_max_body {
        return Err(body_too_large());
      }
      return Err(fail(400, "send the audio in the form field file"));
    };

    let req = match outcome.pre {
      Some(pre) if fields.len() == outcome.pre_field_count => {
        pre.finalize_form(outcome.embeddings_before_file, outcome.context_before_file)?;
        pre
      }
      _ => TranscribeRequest::from_form(
        &fields,
        defaults,
        outcome.embeddings_before_file,
        outcome.context_before_file,
      )?,
    };
    let final_channel = resolve_channel(query_channel, parse_form_channel(&fields)?)?;
    if final_channel != outcome.used_channel {
      let e = "channel must be in the query or before file when the audio is streamed";
      return Err(fail(400, e));
    }
    let final_separate = check_final_separate(query_separate, &fields, outcome.used_separate)?;

    let diarize = req.speakers.is_diarized();
    let include_embeddings = req.speakers.include_embeddings();
    let (pcm, speaker_context, channel_selection) = match outcome.upload {
      // The audio streamed through: only the fields after the file still wait to be applied.
      FinishedUpload::Rolled(mut rolled) => {
        let speaker_context =
          resolve_speaker_context(req.speakers.speaker_context(), rolled.stream_context)?;
        let speakers = rolled.model.model.has_speakers();
        let takes_language = rolled.model.model.takes_language();
        let langs = rolled.model.model.languages();
        self.check_streamed(
          &rolled.used,
          rolled.model.info,
          speakers,
          takes_language,
          langs,
          &req,
        )?;
        let overlap = if let Some(pass) = req.second_pass {
          check_recovery_model(&rolled.model, pass)?;
          self.recover_recording(pass, recording, rolled.total, &mut rolled.transcript)?
        } else {
          None
        };
        let mut options = wavo::Options::default();
        options.language = req.language;
        let profiles = match (
          diarize && (self.cluster_default || include_embeddings),
          rolled.reservoir.as_ref(),
        ) {
          (true, Some(reservoir)) => {
            let clusterer = self.clusterer()?;
            cluster_transcript_reservoir(
              &mut rolled.transcript,
              reservoir,
              rolled.total,
              &clusterer,
              include_embeddings,
            )?
          }
          _ => None,
        };
        let matches = match_validated_profiles(speaker_context.as_deref(), profiles.as_deref())?;
        return Ok(
          Report {
            diarize,
            overlap,
            profiles: profiles.as_deref(),
            matches: matches.as_deref(),
            speaker_context: speaker_context.as_deref(),
            channel_selection: rolled.channel_selection.as_ref(),
            ..Report::new(
              &rolled.model,
              rolled.transcript,
              &rolled.starts,
              u32::try_from(rolled.total / 16).unwrap_or(u32::MAX),
              &options,
            )
          }
          .render(req.format),
        );
      }
      FinishedUpload::Buffered { pcm, stream_context, channel_selection } => {
        let speaker_context =
          resolve_speaker_context(req.speakers.speaker_context(), stream_context)?;
        (pcm, speaker_context, channel_selection)
      }
    };

    if req.vad && req.window.is_whole() {
      return Err(fail(
        400,
        "window_ms=0 runs one pass, and vad=true cuts the audio: drop one of them",
      ));
    }
    let mut options = req.to_options(&self.hotwords);
    let model = self.select(&req.model, options.language.as_deref(), diarize)?;
    check_parakeet_recovery(&model, &options)?;
    let has_speakers = model.model.has_speakers();
    let diarizer = if diarize && !has_speakers { Some(self.speakers()?) } else { None };
    // Holding `Arc<Vad>` inside `options.vad` keeps it alive against `--unload-after` eviction.
    options.vad = self.vad(req.vad)?;
    let cluster = if diarize && (self.cluster_default || include_embeddings) {
      Some(SpeakerCluster {
        embedder: self.clusterer()?,
        include_embeddings,
        context: speaker_context,
      })
    } else {
      None
    };
    let speakers = Speakers::from_parts(diarize, has_speakers, diarizer, cluster);
    let separator =
      if final_separate { Some((self.separator()?, self.separator.name.clone())) } else { None };
    self.run_short(
      model,
      pcm,
      options,
      ShortConfig {
        second_pass: req.second_pass,
        window: req.window,
        format: req.format,
        speakers,
        channel_selection,
        separator,
      },
    )
  }

  fn run_short(
    &self,
    model: Arc<Loaded>,
    pcm: Vec<f32>,
    options: wavo::Options,
    cfg: ShortConfig,
  ) -> Res<Reply> {
    let ShortConfig { window, format, second_pass, speakers, channel_selection, separator } = cfg;
    if let Some(pass) = second_pass {
      check_recovery_model(&model, pass)?;
    }
    let samples = if separator.is_some() {
      ((pcm.len() as u64).saturating_mul(16_000) / SEPARATION_SAMPLE_RATE as u64) as usize
    } else {
      pcm.len()
    };
    if self.batch.enabled
      && second_pass.is_none()
      && separator.is_none()
      && samples <= SHORT_MAX
      && model.model._supports_batch()
      && options.vad.is_none()
      && speakers.is_batchable()
      && window.fits_single(samples)
    {
      return self.batch.run_clip(ClipJob {
        model,
        pcm,
        options,
        format,
        diarize: speakers.is_diarized(),
        channel_selection,
      });
    }
    let diarizer = speakers.diarizer().cloned();
    let (pcm, separation, turns, mut t, starts, model, options) =
      self.batch.run_value(model.info, samples, move |_| {
        let (pcm, separation) = match separator {
          Some((sep, sep_name)) => {
            let (speech, meta) = separate_pcm(&sep, &sep_name, pcm)?;
            (speech, Some(meta))
          }
          None => (pcm, None),
        };
        let turns = diarize_pcm(diarizer.as_deref(), &pcm)?;
        let (t, starts) = transcribe_pcm(&model, &pcm, &options, window)?;
        Ok((pcm, separation, turns, t, starts, model, options))
      })?;
    let overlap = if let Some(pass) = second_pass {
      self.second_pass(pass, bytemuck::cast_slice(&pcm), pcm.len(), &mut t)?
    } else {
      None
    };
    // CPU clustering and profile matching run after the lane is released.
    let report = Report {
      overlap,
      turns: turns.as_deref(),
      channel_selection: channel_selection.as_ref(),
      separation: separation.as_ref(),
      ..Report::new(&model, t, &starts, (pcm.len() / 16) as u32, &options)
    };
    finish_reply(report, &pcm, format, &speakers)
  }

  /// `POST /asr` of whisper-asr-webservice, as Bazarr calls it: the form field `audio_file`, and
  /// in the query `task` (`transcribe` or `translate`), `language` (ASR source hint), `to`
  /// (translation target, default `en`), `output` (txt, srt, vtt, json, verbose_json or
  /// diarized_json), `encode` (`false` for raw 16 kHz mono 16-bit PCM), and optional `channel`,
  /// `model`, `hotwords`, `clean`, `vad`, `diarize`, `glossary`, `window_ms`, `segment`.
  pub(super) fn asr(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
  ) -> Res<Reply> {
    let _upload = self.acquire_upload()?;
    let query = |key| query_value(&head.query, key).filter(|v| !v.is_empty());
    let task = query("task").unwrap_or_else(|| "transcribe".to_string());
    if !matches!(task.as_str(), "transcribe" | "translate") {
      return Err(fail(400, format!("task {task:?} is not transcribe or translate")));
    }
    let translate_to = (task == "translate").then(|| query("to").unwrap_or_else(|| "en".into()));
    let mut glossary = Vec::new();
    if let Some(raw) = query("glossary") {
      translate::parse_glossary(&raw, &mut glossary).map_err(|e| fail(400, format!("{e:#}")))?;
    }

    let req = TranscribeRequest::from_query(&head.query, self.request_defaults())?;
    if req.separate {
      self.ensure_separator_configured()?;
    }
    let diarize = req.speakers.is_diarized();
    let include_embeddings = req.speakers.include_embeddings();
    let model = self.select(&req.model, req.language.as_deref(), diarize)?;
    if let Some(pass) = req.second_pass {
      if translate_to.is_some() {
        return Err(fail(400, format!("{} requires task=transcribe", pass.field())));
      }
      check_recovery_model(&model, pass)?;
    }
    // Fail before reading the upload when the translation model isn't there.
    if translate_to.is_some() {
      let name = &self.translate_model;
      Hub::new().resolve(name).map_err(|_| not_downloaded(name))?;
    }

    let mut options = req.to_options(&self.hotwords);
    check_parakeet_recovery(&model, &options)?;
    let has_speakers = model.model.has_speakers();
    let diarizer = if diarize && !has_speakers { Some(self.speakers()?) } else { None };
    let raw = query("encode").as_deref() == Some("false");
    let mut fields = Vec::new();

    // Everything here is known before the body: stream the pieces as they arrive, keeping only a
    // rolling window of audio (and a bounded clean-span reservoir for MOSS clustering/profiles).
    let want_cluster = diarize && (self.cluster_default || include_embeddings);
    let streamable = req.channel == audio::ChannelMode::Mix
      && !req.separate
      && !req.vad
      && (!diarize || has_speakers)
      && (!(include_embeddings || want_cluster) || has_speakers)
      && !req.window.is_whole();
    if streamable {
      let stream_opts = stream_options(&model, &options, req.window);
      let t_asr = Instant::now();
      let mut stream =
        model.model._stream_with_reservoir(&stream_opts, want_cluster).map_err(transcribe_error)?;
      let mut failure = None;
      let mut recording = None;
      let form_audio = FormAudio { field: "audio_file", raw, channel: req.channel };
      stream_form_audio_into(r, w, head, form_audio, &mut fields, |samples| {
        if req.second_pass.is_some()
          && let Err(e) = record(&mut recording, samples)
        {
          failure = Some(e);
          return ControlFlow::Break(());
        }
        match stream.push(&model.model, samples) {
          Ok(()) => ControlFlow::Continue(()),
          Err(e) => {
            failure = Some(transcribe_error(e));
            ControlFlow::Break(())
          }
        }
      })?;
      if let Some(e) = failure {
        return Err(e);
      }
      let total = stream.total_samples();
      let ms = (total / 16) as u32;
      let (mut t, starts, reservoir) =
        stream._finish_with_reservoir(&model.model).map_err(transcribe_error)?;
      let overlap = if let Some(pass) = req.second_pass {
        self.recover_recording(pass, recording, total, &mut t)?
      } else {
        None
      };
      let asr_ms = t_asr.elapsed().as_millis();
      let profiles = match (want_cluster, reservoir.as_ref()) {
        (true, Some(reservoir)) => {
          let clusterer = self.clusterer()?;
          cluster_transcript_reservoir(&mut t, reservoir, total, &clusterer, include_embeddings)?
        }
        _ => None,
      };
      let report = Report {
        overlap,
        diarize,
        profiles: profiles.as_deref(),
        ..Report::new(&model, t, &starts, ms, &options)
      };
      return match translate_to.as_deref() {
        Some(target) => reply_translate_report(
          report,
          req.format,
          TranslateSpec { target, glossary: &glossary, asr_ms },
          || self.translator(),
        ),
        None => Ok(report.render(req.format)),
      };
    }

    let target_rate = if req.separate { SEPARATION_SAMPLE_RATE } else { 16_000 };
    let form_audio = FormAudio { field: "audio_file", raw, channel: req.channel };
    let (pcm, channel_selection) =
      stream_form_audio_at_rate(r, w, head, form_audio, target_rate, &mut fields)?;
    options.vad = self.vad(req.vad)?;
    let cluster = if want_cluster {
      Some(SpeakerCluster { embedder: self.clusterer()?, include_embeddings, context: None })
    } else {
      None
    };
    let speakers = Speakers::from_parts(diarize, has_speakers, diarizer, cluster);
    let separator =
      if req.separate { Some((self.separator()?, self.separator.name.clone())) } else { None };
    match translate_to.as_deref() {
      Some(target) => {
        let translator = Arc::clone(&self.translator);
        let translate_model = self.translate_model.clone();
        let backend = self.backend;
        let translate_info = hub::lookup(&translate_model).unwrap_or(model.info);
        reply_translate(
          &self.batch,
          TranslateJob {
            model,
            pcm,
            options,
            window: req.window,
            format: req.format,
            speakers,
            translate_info,
            target: target.to_string(),
            glossary,
            channel_selection,
            separator,
          },
          move || load_translator_in(&translator, &translate_model, backend),
        )
      }
      None => self.run_short(
        model,
        pcm,
        options,
        ShortConfig {
          second_pass: req.second_pass,
          window: req.window,
          format: req.format,
          speakers,
          channel_selection,
          separator,
        },
      ),
    }
  }

  pub(super) fn multichannel_stream_eligible(
    &self,
    pre: &TranscribeRequest,
    effective_channel: audio::ChannelMode,
  ) -> bool {
    let routed =
      self.route_request(&pre.model, pre.language.as_deref(), pre.speakers.is_diarized());
    multichannel_stream_eligible_for(pre, effective_channel, routed.info())
  }

  fn validate_pre_file_context(
    &self,
    pre: &TranscribeRequest,
  ) -> Res<Option<Arc<wavo::ValidatedDictionary>>> {
    match pre.speakers.speaker_context() {
      Some(raw) => {
        check_speaker_context_opts(pre.format, None, true)?;
        Ok(Some(Arc::new(validate_speaker_context(
          raw,
          output::clusterer_pin(),
          wavo::_SPEAKER_EMB_DIM,
        )?)))
      }
      None => Ok(None),
    }
  }

  /// Shared streaming backpressure/batching handoff for both mono and selected multichannel
  /// uploads: feeds chunks through [`Upload::push`] into [`wavo::Stream`] (`flush_ready`/refill)
  /// or keeps short inputs buffered for `run_short`/`ShortBatcher`.
  fn push_upload(
    &self,
    upload: &mut Upload,
    recording: &mut Option<audio::TempSpool>,
    samples: &[f32],
    pre: &TranscribeRequest,
    allow_multichannel: bool,
    validated_ctx: &Option<Arc<wavo::ValidatedDictionary>>,
  ) -> ControlFlow<()> {
    if pre.second_pass.is_some() {
      // Start the recording exactly when the rolling stream takes ownership of pending PCM.
      let result = match upload {
        Upload::Buffering { pending, cap: Some(cap), .. }
          if pending.len() + samples.len() > *cap =>
        {
          record(recording, pending).and_then(|()| record(recording, samples))
        }
        Upload::Rolling { .. } => record(recording, samples),
        _ => Ok(()),
      };
      if let Err(e) = result {
        *upload = Upload::Failed(e);
        return ControlFlow::Break(());
      }
    }
    upload.push(
      samples,
      || self.stream_start_for(pre, allow_multichannel, validated_ctx.clone()),
      |model, stream, owned| stream.push_owned(&model.model, owned).map_err(transcribe_error),
      |model, stream, chunk| stream.push(&model.model, chunk).map_err(transcribe_error),
    )
  }

  /// How much audio the file callback buffers before it starts transcribing as it streams: two
  /// windows of the requested model (without loading model 0 when another model is named), or
  /// `None` when the request asks for one pass.
  fn buffer_cap_for(
    &self,
    pre: &TranscribeRequest,
    allow_multichannel: bool,
  ) -> Res<Option<usize>> {
    if !allow_multichannel && upload_needs_full_audio(pre) {
      return Ok(None);
    }
    if allow_multichannel && (pre.window.is_whole() || pre.vad || pre.separate) {
      return Ok(None);
    }
    let window = match pre.window {
      Window::Whole => return Ok(None),
      Window::Ms(ms) => ms.get(),
      Window::Auto => {
        let diarize = pre.speakers.is_diarized();
        match self.route_request(&pre.model, pre.language.as_deref(), diarize) {
          Route::Given { index, .. } => self.given(index)?.model.max_audio_ms().unwrap_or(60_000),
          Route::Model { info, name, .. } => {
            self.pick_info(info, name)?.model.max_audio_ms().unwrap_or(60_000)
          }
          Route::NeedsDiarize(_)
          | Route::NotDownloaded { .. }
          | Route::UnsupportedLanguage { .. }
          | Route::NoModels => 60_000,
        }
      }
    };
    Ok(Some(2usize.saturating_mul((window as usize).saturating_mul(16))))
  }

  /// Whether an upload can stream through window-by-window, or must buffer the full PCM before
  /// transcribing (VAD, non-`Mix` channel when not on the multichannel WAV path, single-window,
  /// speaker clustering, or diarization by a model without native speakers).
  fn stream_start_for(
    &self,
    pre: &TranscribeRequest,
    allow_multichannel: bool,
    existing_context: Option<Arc<wavo::ValidatedDictionary>>,
  ) -> Res<UploadStart> {
    if !allow_multichannel && upload_needs_full_audio(pre) {
      return Ok(UploadStart::Buffer(None));
    }
    if allow_multichannel && (pre.window.is_whole() || pre.vad || pre.separate) {
      return Ok(UploadStart::Buffer(existing_context));
    }

    let mut options = pre.to_options(&self.hotwords);
    options.window_ms = pre.window.stream_ms();
    let diarize = pre.speakers.is_diarized();
    let explicit_embeddings = pre.speakers.include_embeddings();
    // Validate speaker_context once here before selecting models or running streaming ASR.
    let validated_context = match existing_context {
      Some(ctx) => Some(ctx),
      None => self.validate_pre_file_context(pre)?,
    };
    let has_context = validated_context.is_some();
    let model = self.select(&pre.model, options.language.as_deref(), diarize)?;
    check_parakeet_recovery(&model, &options)?;
    if let Some(pass) = pre.second_pass {
      check_recovery_model(&model, pass)?;
    }
    if !model.model.has_speakers() && (diarize || explicit_embeddings || has_context) {
      return Ok(UploadStart::Buffer(validated_context));
    }

    let used = Used {
      model_name: pre.model.clone(),
      language: options.language.clone(),
      hotwords: pre.hotwords.clone(),
      parakeet_recovery: options.parakeet_recovery,
      window: pre.window,
      clean: options.clean,
      diarize,
    };
    let capture_spans = model.model.has_speakers()
      && ((diarize && self.cluster_default) || explicit_embeddings || has_context);
    let options = stream_options(&model, &options, pre.window);
    let stream =
      model.model._stream_with_reservoir(&options, capture_spans).map_err(transcribe_error)?;
    Ok(UploadStart::Stream { model, stream, used, stream_context: validated_context })
  }
}
