// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::io::{BufRead, Write};
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Instant;

use wavo::hub::{self, Hub};

use super::batch::{ClipJob, SHORT_MAX};
use super::options::{
  ResponseFormat, SpeakerCluster, Speakers, TranscribeRequest, Window, extension, parse_channel,
  query_value, stream_options, upload_needs_full_audio,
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
  MAX_BODY, MAX_SPEAKER_CONTEXT, Reply, Rolled, SPEAKER_CONTEXT_FIELD, Server, StreamStart,
  UploadMode, Used, not_downloaded,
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
    let defaults = self.request_defaults();
    let query_channel = http::query(&head.query, "channel").filter(|v| !v.is_empty());
    let channel = parse_channel(query_channel)?;
    let mut fields = Vec::new();

    // What streaming the file decided while the upload arrived.
    let mut buffered: Option<Vec<f32>> = None;
    let mut rolled: Option<Rolled> = None;
    let mut stream_context: Option<Arc<wavo::ValidatedDictionary>> = None;
    let mut pre_req: Option<TranscribeRequest> = None;
    let mut pre_field_count = 0usize;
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

        let pre = TranscribeRequest::from_form_pre_file(seen, defaults)?;
        let cap = self.buffer_cap(&pre)?;
        pre_field_count = seen.len();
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
          match self.stream_start(&pre) {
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
        pre_req = Some(pre);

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

    let req = match pre_req {
      Some(pre) if fields.len() == pre_field_count => {
        pre.finalize_form(embeddings_before_file, context_before_file)?;
        pre
      }
      _ => TranscribeRequest::from_form(
        &fields,
        defaults,
        embeddings_before_file,
        context_before_file,
      )?,
    };
    if query_channel.is_none() && req.channel != audio::ChannelMode::Mix {
      let e = "channel must be in the query when the audio is streamed";
      return Err(fail(400, e));
    }

    let diarize = req.speakers.is_diarized();
    let include_embeddings = req.speakers.include_embeddings();
    let speaker_context = match req.speakers.speaker_context() {
      Some(raw) => match stream_context {
        Some(dict) => Some(dict),
        None => Some(Arc::new(validate_speaker_context(
          raw,
          output::clusterer_pin(),
          wavo::_SPEAKER_EMB_DIM,
        )?)),
      },
      None => None,
    };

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
        &req,
      )?;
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
      return Ok(reply_transcript_with_matches(
        &rolled.model,
        &rolled.transcript,
        &rolled.starts,
        (rolled.total / 16) as u32,
        req.format,
        diarize,
        None,
        &options,
        profiles.as_deref(),
        matches.as_deref(),
      ));
    }

    let pcm = buffered.unwrap_or_default();
    if req.vad && req.window.is_whole() {
      return Err(fail(
        400,
        "window_ms=0 runs one pass, and vad=true cuts the audio: drop one of them",
      ));
    }
    let mut options = req.to_options(&self.hotwords);
    let model = self.select(&req.model, options.language.as_deref(), diarize)?;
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
    self.run_short(model, pcm, options, req.window, req.format, speakers)
  }

  fn run_short(
    &self,
    model: Arc<Loaded>,
    pcm: Vec<f32>,
    options: wavo::Options,
    window: Window,
    format: ResponseFormat,
    speakers: Speakers,
  ) -> Res<Reply> {
    let samples = pcm.len();
    if self.batch.enabled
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
      });
    }
    let diarizer = speakers.diarizer().cloned();
    let (pcm, turns, t, starts, model, options) =
      self.batch.run_value(model.info, samples, move |_| {
        let turns = diarize_pcm(diarizer.as_deref(), &pcm)?;
        let (t, starts) = transcribe_pcm(&model, &pcm, &options, window)?;
        Ok((pcm, turns, t, starts, model, options))
      })?;
    // CPU clustering and profile matching run after the lane is released.
    finish_reply(&model, t, &starts, &pcm, &options, format, &speakers, turns.as_deref())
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
    let diarize = req.speakers.is_diarized();
    let include_embeddings = req.speakers.include_embeddings();
    let model = self.select(&req.model, req.language.as_deref(), diarize)?;
    // Fail before reading the upload when the translation model isn't there.
    if translate_to.is_some() {
      let name = &self.translate_model;
      Hub::new().resolve(name).map_err(|_| not_downloaded(name))?;
    }

    let mut options = req.to_options(&self.hotwords);
    let has_speakers = model.model.has_speakers();
    let diarizer = if diarize && !has_speakers { Some(self.speakers()?) } else { None };
    let raw = query("encode").as_deref() == Some("false");
    let mut fields = Vec::new();

    // Everything here is known before the body: stream the pieces as they arrive, keeping only a
    // rolling window of audio (and a bounded clean-span reservoir for MOSS clustering/profiles).
    let want_cluster = diarize && (self.cluster_default || include_embeddings);
    let streamable = req.channel == audio::ChannelMode::Mix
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
      stream_form_audio_into(r, w, head, "audio_file", raw, req.channel, &mut fields, |samples| {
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
          req.format,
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
          req.format,
          diarize,
          None,
          &options,
          profiles.as_deref(),
        )),
      };
    }

    let pcm = stream_form_audio(r, w, head, "audio_file", raw, req.channel, &mut fields)?;
    options.vad = self.vad(req.vad)?;
    let cluster = if want_cluster {
      Some(SpeakerCluster { embedder: self.clusterer()?, include_embeddings, context: None })
    } else {
      None
    };
    let speakers = Speakers::from_parts(diarize, has_speakers, diarizer, cluster);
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
          req.window,
          req.format,
          speakers,
          translate_info,
          move || load_translator_in(&translator, &translate_model, backend),
          target,
          &glossary,
        )
      }
      None => self.run_short(model, pcm, options, req.window, req.format, speakers),
    }
  }

  /// How much audio the file callback buffers before it starts transcribing as it streams: two
  /// windows of the requested model (without loading model 0 when another model is named), or
  /// `None` when the request asks for one pass.
  fn buffer_cap(&self, pre: &TranscribeRequest) -> Res<Option<usize>> {
    if upload_needs_full_audio(pre) {
      return Ok(None);
    }
    let window = match pre.window {
      Window::Whole => return Ok(None),
      Window::Ms(ms) => ms.get(),
      Window::Auto => {
        let diarize = pre.speakers.is_diarized();
        match self.choose_model_info(&pre.model, pre.language.as_deref(), diarize) {
          Some(info) => self
            .pick_info(info, if pre.model.is_empty() { info.name } else { &pre.model })?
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
  fn stream_start(&self, pre: &TranscribeRequest) -> Res<UploadMode> {
    if upload_needs_full_audio(pre) {
      return Ok(UploadMode::Buffer(None));
    }

    let mut options = pre.to_options(&self.hotwords);
    options.window_ms = pre.window.stream_ms();
    let diarize = pre.speakers.is_diarized();
    let explicit_embeddings = pre.speakers.include_embeddings();
    // Validate speaker_context once here before selecting models or running streaming ASR.
    let validated_context = match pre.speakers.speaker_context() {
      Some(raw) => {
        check_speaker_context_opts(pre.format, None, true)?;
        Some(Arc::new(validate_speaker_context(
          raw,
          output::clusterer_pin(),
          wavo::_SPEAKER_EMB_DIM,
        )?))
      }
      None => None,
    };
    let has_context = validated_context.is_some();
    let model = self.select(&pre.model, options.language.as_deref(), diarize)?;
    if !model.model.has_speakers()
      && (diarize || explicit_embeddings || has_context || self.cluster_default)
    {
      return Ok(UploadMode::Buffer(validated_context));
    }

    let used = Used {
      model_name: pre.model.clone(),
      language: options.language.clone(),
      hotwords: pre.hotwords.clone(),
      window: pre.window,
      clean: options.clean,
      diarize,
    };
    let capture_spans =
      model.model.has_speakers() && (self.cluster_default || explicit_embeddings || has_context);
    let options = stream_options(&model, &options, pre.window);
    Ok(UploadMode::Stream(StreamStart { model, options, used, capture_spans, validated_context }))
  }
}
