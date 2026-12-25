// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::io::{BufRead, Write};
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Instant;

use wavo::hub::{self, Hub};

use super::batch::{ClipJob, SHORT_MAX};
use super::options::{
  channel_mode, extension, form_field, form_text, parse_bool, parse_channel, parse_window,
  stream_options, unescape_query, upload_needs_full_audio,
};
use super::reply::{finish_reply, reply_transcript_with_matches, reply_transcript_with_profiles};
use super::slots::{Loaded, load_translator_in};
use super::speaker_context::{
  check_speaker_context_opts, cluster_transcript_reservoir, match_validated_profiles,
  validate_speaker_context,
};
use super::translate::{reply_translate, reply_translate_transcript_with_profiles};
use super::upload::{
  extend_capped, stream_audio, stream_audio_into, stream_form_audio, stream_form_audio_into,
};
use super::{
  ASR_FORMATS, FORMATS, HOTWORDS_FIELD, MAX_BODY, MAX_HOTWORDS, MAX_SPEAKER_CONTEXT, Reply, Rolled,
  SPEAKER_CONTEXT_FIELD, Server, StreamStart, UploadMode, Used, not_downloaded,
};
use crate::http::{self, Fail, Head, Res, fail};
use crate::{audio, output, split, translate};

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

/// `pcm` through [`split::transcribe`], with `segment_ms` as the piece length.
pub(super) fn transcribe_pcm(
  m: &Loaded,
  pcm: &[f32],
  o: &wavo::Options,
  segment_ms: Option<u32>,
) -> Res<(wavo::Transcript, Vec<usize>)> {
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

impl Server {
  /// `POST /v1/audio/transcriptions` with OpenAI's form: `file`, `model`, `language`,
  /// `response_format`, and wavo's `hotwords`, which replace `--hotwords`, `clean`, `vad`,
  /// `diarize`, `window_ms` (or `segment` in seconds; `0` runs one pass), and optional `channel`
  /// (`mix|center|auto-center`, via query param or form field). The rest is ignored,
  /// `prompt` too: free text for Whisper, split into terms it would boost arbitrary words.
  pub(super) fn transcribe(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
  ) -> Res<Reply> {
    let _upload = self.acquire_upload()?;
    let query_channel = http::query(&head.query, "channel").filter(|v| !v.is_empty());
    let channel = parse_channel(query_channel)?;
    let mut fields = Vec::new();

    // What streaming the file decided while the upload arrived.
    let mut buffered: Option<Vec<f32>> = None;
    let mut rolled: Option<Rolled> = None;
    let mut stream_context: Option<Arc<wavo::ValidatedDictionary>> = None;
    let mut embeddings_before_file = false;
    let mut context_before_file = false;
    let mut failure: Option<Fail> = None;

    let found = http::multipart_stream_with_limits(
      r,
      w,
      head,
      MAX_BODY,
      "file",
      &[(SPEAKER_CONTEXT_FIELD, MAX_SPEAKER_CONTEXT)],
      &mut fields,
      |filename, reader, seen| {
        embeddings_before_file = seen.iter().any(|(name, _)| name == "include_embeddings");
        context_before_file = seen.iter().any(|(name, _)| name == SPEAKER_CONTEXT_FIELD);
        let ext = extension(filename);
        if channel != audio::ChannelMode::Mix {
          // Channel selection needs the whole interleaved track.
          let mut pcm = Vec::new();
          stream_audio(reader, ext, false, channel, &mut pcm)?;
          buffered = Some(pcm);
          return Ok(());
        }

        let cap = self.buffer_cap(seen)?;
        let mut pending: Vec<f32> = Vec::new();
        let mut rolling_model: Option<Arc<Loaded>> = None;
        let mut rolling: Option<wavo::Stream> = None;
        let mut used: Option<Used> = None;
        let mut give_up = cap.is_none();

        stream_audio_into(reader, ext, false, channel, &mut |samples| {
          if let Some(st) = rolling.as_mut() {
            if let Err(e) = st.push(&rolling_model.as_ref().unwrap().model, samples) {
              failure = Some(transcribe_error(e));
              return ControlFlow::Break(());
            }
            return ControlFlow::Continue(());
          }
          let Some(limit) = cap else {
            pending.extend_from_slice(samples);
            return ControlFlow::Continue(());
          };
          if give_up || pending.len().saturating_add(samples.len()) <= limit {
            extend_capped(&mut pending, samples, (!give_up).then_some(limit));
            return ControlFlow::Continue(());
          }

          // Past two windows: hand `pending` off before appending `samples` so the staging
          // buffer stays within `limit` instead of doubling to 2x `limit`.
          match self.stream_start(seen) {
            Ok(UploadMode::Stream(start)) => {
              stream_context = start.validated_context;
              rolling_model = Some(start.model);
              let model = &rolling_model.as_ref().unwrap().model;
              let mut stream =
                match model._stream_with_reservoir(&start.options, start.capture_spans) {
                  Ok(stream) => stream,
                  Err(e) => {
                    failure = Some(transcribe_error(e));
                    return ControlFlow::Break(());
                  }
                };
              if let Err(e) = stream.push_owned(model, std::mem::take(&mut pending)) {
                failure = Some(transcribe_error(e));
                return ControlFlow::Break(());
              }
              if let Err(e) = stream.push(model, samples) {
                failure = Some(transcribe_error(e));
                return ControlFlow::Break(());
              }
              rolling = Some(stream);
              used = Some(start.used);
            }
            Ok(UploadMode::Buffer(ctx)) => {
              if ctx.is_some() {
                stream_context = ctx;
              }
              give_up = true;
              pending.extend_from_slice(samples);
            }
            Err(e) => {
              failure = Some(e);
              return ControlFlow::Break(());
            }
          }
          ControlFlow::Continue(())
        })?;

        if failure.is_some() {
          return Ok(());
        }
        match rolling.take() {
          Some(stream) => {
            let model = rolling_model.take().expect("a started stream has its model");
            let total = stream.total_samples();
            match stream._finish_with_reservoir(&model.model) {
              Ok((transcript, starts, reservoir)) => {
                rolled = Some(Rolled {
                  model,
                  transcript,
                  starts,
                  total,
                  used: used.expect("a started stream has its settings"),
                  reservoir,
                });
              }
              Err(e) => failure = Some(transcribe_error(e)),
            }
          }
          None => buffered = Some(pending),
        }
        Ok(())
      },
    )?;
    if found.is_none() {
      return Err(fail(400, "send the audio in the form field file"));
    }
    if let Some(e) = failure {
      return Err(e);
    }

    let field = |name| form_field(&fields, name);
    let form_channel = field("channel")?;
    if channel != parse_channel(query_channel.or(form_channel.as_deref()))? {
      let e = "channel must be in the query when the audio is streamed";
      return Err(fail(400, e));
    }
    if field("stream")?.is_some_and(|s| s == "true") {
      return Err(fail(400, "stream=true is not supported: the response holds the whole text"));
    }

    let format = field("response_format")?.filter(|f| !f.is_empty()).unwrap_or("json".into());
    if !FORMATS.contains(&format.as_str()) {
      let formats = FORMATS.join(", ");
      return Err(fail(400, format!("response_format {format:?} is not one of {formats}")));
    }
    let diarize_flag = parse_bool("diarize", field("diarize")?.as_deref())?.unwrap_or(false);
    let diarize = diarize_flag || format == "diarized_json";
    let explicit_embeddings =
      parse_bool("include_embeddings", field("include_embeddings")?.as_deref())?;
    let raw_context = form_text(&fields, SPEAKER_CONTEXT_FIELD, MAX_SPEAKER_CONTEXT)?;
    let speaker_context = match raw_context {
      Some(raw) => {
        check_speaker_context_opts(&format, explicit_embeddings, context_before_file)?;
        match stream_context {
          Some(dict) => Some(dict),
          None => Some(Arc::new(validate_speaker_context(
            &raw,
            output::clusterer_pin(),
            wavo::_SPEAKER_EMB_DIM,
          )?)),
        }
      }
      None => None,
    };
    let include_embeddings = explicit_embeddings.unwrap_or(false) || speaker_context.is_some();
    if include_embeddings && format != "diarized_json" {
      return Err(fail(400, "include_embeddings requires response_format=diarized_json"));
    }

    // Enforce the same field order for short buffered clips and long streamed recordings.
    if include_embeddings && speaker_context.is_none() && !embeddings_before_file {
      return Err(fail(400, "include_embeddings must be sent before file"));
    }

    // The audio streamed through: only the fields after the file still wait to be applied.
    if let Some(mut rolled) = rolled {
      let speakers = rolled.model.model.has_speakers();
      let takes_language = rolled.model.model.takes_language();
      let langs = rolled.model.model.languages();
      self.check_streamed(
        &rolled.used,
        rolled.model.info,
        speakers,
        takes_language,
        langs,
        &fields,
        diarize,
      )?;
      let mut options = wavo::Options::default();
      options.language = field("language")?.filter(|l| !l.is_empty());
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
      return Ok(reply_transcript_with_matches(
        &rolled.model,
        &rolled.transcript,
        &rolled.starts,
        (rolled.total / 16) as u32,
        &format,
        diarize,
        None,
        &options,
        profiles.as_deref(),
        matches.as_deref(),
      ));
    }

    let pcm = buffered.unwrap_or_default();
    let mut options = wavo::Options::default();
    options.language = field("language")?.filter(|l| !l.is_empty());
    options.hotwords = match form_text(&fields, HOTWORDS_FIELD, MAX_HOTWORDS)? {
      Some(terms) => {
        let mut list = Vec::new();
        crate::add_terms(&mut list, &terms.replace(',', "\n"));
        list
      }
      None => self.hotwords.clone(),
    };
    options.clean = parse_bool("clean", field("clean")?.as_deref())?.unwrap_or(self.clean);
    let use_vad = parse_bool("vad", field("vad")?.as_deref())?.unwrap_or(self.vad_default);
    let segment_ms = parse_window(field("window_ms")?.as_deref(), field("segment")?.as_deref())?;
    if use_vad && segment_ms == Some(0) {
      return Err(fail(
        400,
        "window_ms=0 runs one pass, and vad=true cuts the audio: drop one of them",
      ));
    }

    let name = field("model")?.unwrap_or_default();
    let model = self.select(&name, options.language.as_deref(), diarize)?;
    let speakers =
      if diarize && !model.model.has_speakers() { Some(self.speakers()?) } else { None };
    // Holding `Arc<Vad>` inside `options.vad` keeps it alive against `--unload-after` eviction.
    options.vad = self.vad(use_vad)?;
    let clusterer = if diarize && (self.cluster_default || include_embeddings) {
      Some(self.clusterer()?)
    } else {
      None
    };
    self.run_short(
      model,
      pcm,
      options,
      segment_ms,
      &format,
      diarize,
      speakers,
      clusterer,
      include_embeddings,
      speaker_context,
    )
  }

  #[allow(clippy::too_many_arguments)]
  fn run_short(
    &self,
    model: Arc<Loaded>,
    pcm: Vec<f32>,
    options: wavo::Options,
    segment_ms: Option<u32>,
    format: &str,
    diarize: bool,
    speakers: Option<Arc<wavo::Diarizer>>,
    clusterer: Option<Arc<wavo::SpeakerEmbedder>>,
    include_embeddings: bool,
    speaker_context: Option<Arc<wavo::ValidatedDictionary>>,
  ) -> Res<Reply> {
    let samples = pcm.len();
    let single_window =
      segment_ms.is_none_or(|ms| ms == 0 || (ms as usize).saturating_mul(16) >= samples);
    if self.batch.enabled
      && samples <= SHORT_MAX
      && model.model._supports_batch()
      && options.vad.is_none()
      && speakers.is_none()
      && clusterer.is_none()
      && !include_embeddings
      && speaker_context.is_none()
      && single_window
    {
      return self.batch.run_clip(ClipJob {
        model,
        pcm,
        options,
        format: format.to_string(),
        diarize,
      });
    }
    let (pcm, turns, t, starts, model, options) =
      self.batch.run_value(model.info, samples, move |_| {
        let turns = diarize_pcm(speakers.as_deref(), &pcm)?;
        let (t, starts) = transcribe_pcm(&model, &pcm, &options, segment_ms)?;
        Ok((pcm, turns, t, starts, model, options))
      })?;
    // CPU clustering and profile matching run after the lane is released.
    finish_reply(
      &model,
      t,
      &starts,
      &pcm,
      &options,
      format,
      diarize,
      turns.as_deref(),
      clusterer.as_deref(),
      include_embeddings,
      speaker_context.as_deref(),
    )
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
    let raw_query = |key| http::query(&head.query, key).map(unescape_query);
    let query = |key| raw_query(key).filter(|v| !v.is_empty());
    let task = query("task").unwrap_or_else(|| "transcribe".to_string());
    if !matches!(task.as_str(), "transcribe" | "translate") {
      return Err(fail(400, format!("task {task:?} is not transcribe or translate")));
    }
    let translate_to = (task == "translate").then(|| query("to").unwrap_or_else(|| "en".into()));
    let mut glossary = Vec::new();
    if let Some(raw) = query("glossary") {
      translate::parse_glossary(&raw, &mut glossary).map_err(|e| fail(400, format!("{e:#}")))?;
    }

    let output = query("output").unwrap_or_else(|| "txt".to_string());
    let Some(&(_, format)) = ASR_FORMATS.iter().find(|f| f.0 == output) else {
      return Err(fail(
        400,
        format!("output {output:?} is not one of txt, srt, vtt, json, verbose_json, diarized_json"),
      ));
    };
    let channel = channel_mode(head)?;
    let use_vad = parse_bool("vad", query("vad").as_deref())?.unwrap_or(self.vad_default);
    let segment_ms = parse_window(query("window_ms").as_deref(), query("segment").as_deref())?;
    if use_vad && segment_ms == Some(0) {
      return Err(fail(
        400,
        "window_ms=0 runs one pass, and vad=true cuts the audio: drop one of them",
      ));
    }
    let diarize = parse_bool("diarize", query("diarize").as_deref())?.unwrap_or(false)
      || format == "diarized_json";
    let include_embeddings =
      parse_bool("include_embeddings", query("include_embeddings").as_deref())?.unwrap_or(false);
    if include_embeddings && format != "diarized_json" {
      return Err(fail(400, "include_embeddings requires output=diarized_json"));
    }
    let model_name = query("model").unwrap_or_default();
    let model = self.select(&model_name, query("language").as_deref(), diarize)?;
    // Fail before reading the upload when the translation model isn't there.
    if translate_to.is_some() {
      let name = &self.translate_model;
      Hub::new().resolve(name).map_err(|_| not_downloaded(name))?;
    }

    let mut options = wavo::Options::default();
    options.language = query("language");
    options.hotwords = match raw_query(HOTWORDS_FIELD) {
      Some(terms) => {
        let mut list = Vec::new();
        crate::add_terms(&mut list, &terms.replace(',', "\n"));
        list
      }
      None => self.hotwords.clone(),
    };
    options.clean = parse_bool("clean", query("clean").as_deref())?.unwrap_or(self.clean);
    let speakers =
      if diarize && !model.model.has_speakers() { Some(self.speakers()?) } else { None };
    let raw = query("encode").as_deref() == Some("false");
    let mut fields = Vec::new();

    // Everything here is known before the body: stream the pieces as they arrive, keeping only a
    // rolling window of audio (and a bounded clean-span reservoir for MOSS clustering/profiles).
    let want_cluster = diarize && (self.cluster_default || include_embeddings);
    let streamable = channel == audio::ChannelMode::Mix
      && !use_vad
      && (!diarize || model.model.has_speakers())
      && (!(include_embeddings || want_cluster) || model.model.has_speakers())
      && !matches!(segment_ms, Some(0 | u32::MAX));
    if streamable {
      let stream_opts = stream_options(&model, &options, segment_ms);
      let t_asr = Instant::now();
      let mut stream =
        model.model._stream_with_reservoir(&stream_opts, want_cluster).map_err(transcribe_error)?;
      let mut failure = None;
      stream_form_audio_into(r, w, head, "audio_file", raw, channel, &mut fields, |samples| {
        match stream.push(&model.model, samples) {
          Ok(()) => ControlFlow::Continue(()),
          Err(e) => {
            failure = Some(e);
            ControlFlow::Break(())
          }
        }
      })?;
      if let Some(e) = failure {
        return Err(transcribe_error(e));
      }
      let total = stream.total_samples();
      let ms = (total / 16) as u32;
      let (mut t, starts, reservoir) =
        stream._finish_with_reservoir(&model.model).map_err(transcribe_error)?;
      let asr_ms = t_asr.elapsed().as_millis();
      let profiles = match (want_cluster, reservoir.as_ref()) {
        (true, Some(reservoir)) => {
          let clusterer = self.clusterer()?;
          cluster_transcript_reservoir(&mut t, reservoir, total, &clusterer, include_embeddings)?
        }
        _ => None,
      };
      return match translate_to.as_deref() {
        Some(target) => reply_translate_transcript_with_profiles(
          &model,
          t,
          &starts,
          ms,
          format,
          diarize,
          None,
          &options,
          || self.translator(),
          target,
          &glossary,
          asr_ms,
          profiles.as_deref(),
        ),
        None => Ok(reply_transcript_with_profiles(
          &model,
          &t,
          &starts,
          ms,
          format,
          diarize,
          None,
          &options,
          profiles.as_deref(),
        )),
      };
    }

    let pcm = stream_form_audio(r, w, head, "audio_file", raw, channel, &mut fields)?;
    options.vad = self.vad(use_vad)?;
    let clusterer = if diarize && (self.cluster_default || include_embeddings) {
      Some(self.clusterer()?)
    } else {
      None
    };
    match translate_to.as_deref() {
      Some(target) => {
        let translator = Arc::clone(&self.translator);
        let translate_model = self.translate_model.clone();
        let backend = self.backend;
        let translate_info = hub::lookup(&translate_model).unwrap_or(model.info);
        reply_translate(
          &self.batch,
          model,
          pcm,
          options,
          segment_ms,
          format,
          diarize,
          speakers,
          clusterer,
          include_embeddings,
          translate_info,
          move || load_translator_in(&translator, &translate_model, backend),
          target,
          &glossary,
        )
      }
      None => self.run_short(
        model,
        pcm,
        options,
        segment_ms,
        format,
        diarize,
        speakers,
        clusterer,
        include_embeddings,
        None,
      ),
    }
  }

  /// How much audio the file callback buffers before it starts transcribing as it streams: two
  /// windows of the requested model (without loading model 0 when another model is named), or
  /// `None` when the request asks for one pass.
  fn buffer_cap(&self, seen: &[(String, Vec<u8>)]) -> Res<Option<usize>> {
    let field = |name| form_field(seen, name);
    let segment_ms = parse_window(field("window_ms")?.as_deref(), field("segment")?.as_deref())?;
    let window = match segment_ms {
      Some(0 | u32::MAX) => return Ok(None),
      Some(ms) => ms,
      None => {
        let name = field("model")?.unwrap_or_default();
        let lang = field("language")?.filter(|l| !l.is_empty());
        let format = field("response_format")?.filter(|f| !f.is_empty()).unwrap_or("json".into());
        let diarize = parse_bool("diarize", field("diarize")?.as_deref())?.unwrap_or(false)
          || format == "diarized_json";
        match self.choose_model_info(&name, lang.as_deref(), diarize) {
          Some(info) => self
            .pick_info(info, if name.is_empty() { info.name } else { &name })?
            .model
            .max_audio_ms()
            .unwrap_or(60_000),
          None => 60_000,
        }
      }
    };
    Ok(Some(2 * (window as usize).saturating_mul(16)))
  }

  /// Whether an upload can stream through window-by-window, or must buffer the full PCM before
  /// transcribing (VAD, non-`Mix` channel, single-window, speaker clustering, or diarization by a
  /// model without native speakers).
  fn stream_start(&self, seen: &[(String, Vec<u8>)]) -> Res<UploadMode> {
    if upload_needs_full_audio(seen, self.vad_default, self.cluster_default)? {
      return Ok(UploadMode::Buffer(None));
    }

    let field = |name| form_field(seen, name);
    let segment_ms = parse_window(field("window_ms")?.as_deref(), field("segment")?.as_deref())?;
    let format = field("response_format")?.filter(|f| !f.is_empty()).unwrap_or("json".into());
    let diarize = parse_bool("diarize", field("diarize")?.as_deref())?.unwrap_or(false)
      || format == "diarized_json";

    let mut options = wavo::Options::default();
    options.language = field("language")?.filter(|l| !l.is_empty());
    let hotwords = form_text(seen, HOTWORDS_FIELD, MAX_HOTWORDS)?;
    options.hotwords = match &hotwords {
      Some(terms) => {
        let mut list = Vec::new();
        crate::add_terms(&mut list, &terms.replace(',', "\n"));
        list
      }
      None => self.hotwords.clone(),
    };
    options.clean = parse_bool("clean", field("clean")?.as_deref())?.unwrap_or(self.clean);
    options.window_ms = segment_ms;

    let name = field("model")?.unwrap_or_default();
    let explicit_embeddings_opt =
      parse_bool("include_embeddings", field("include_embeddings")?.as_deref())?;
    let explicit_embeddings = explicit_embeddings_opt.unwrap_or(false);
    // Validate speaker_context once here before selecting models or running streaming ASR.
    let validated_context = match form_text(seen, SPEAKER_CONTEXT_FIELD, MAX_SPEAKER_CONTEXT)? {
      Some(raw) => {
        check_speaker_context_opts(&format, explicit_embeddings_opt, true)?;
        Some(Arc::new(validate_speaker_context(
          &raw,
          output::clusterer_pin(),
          wavo::_SPEAKER_EMB_DIM,
        )?))
      }
      None => None,
    };
    let has_context = validated_context.is_some();
    let model = self.select(&name, options.language.as_deref(), diarize)?;
    if !model.model.has_speakers()
      && (diarize || explicit_embeddings || has_context || self.cluster_default)
    {
      return Ok(UploadMode::Buffer(validated_context));
    }

    let used = Used {
      model_name: name,
      language: options.language.clone(),
      hotwords,
      segment_ms,
      clean: options.clean,
      diarize,
    };
    let capture_spans =
      model.model.has_speakers() && (self.cluster_default || explicit_embeddings || has_context);
    let options = stream_options(&model, &options, segment_ms);
    Ok(UploadMode::Stream(StreamStart { model, options, used, capture_spans, validated_context }))
  }
}
