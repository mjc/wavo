// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::borrow::Cow;
use std::io::{BufRead, Write};
use std::sync::Arc;
use std::time::Instant;

use wavo::hub::ModelInfo;

use super::batch::ShortBatcher;
use super::options::{ResponseFormat, Speakers, Window, query_value, unescape_query};
use super::reply::{Report, Translation};
use super::slots::Loaded;
use super::speaker_context::cluster_transcript;
use super::transcribe::{diarize_pcm, separate_pcm, transcribe_pcm};
use super::{JSON, MAX_BODY, Reply, Server, TEXT};
use crate::http::{self, Head, Res, fail};
use crate::{audio, output, subtitles, translate};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TranslateHttpMode {
  Json,
  Text,
  Srt,
  Vtt,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TranslatePayload {
  Text(String),
  Texts(Vec<String>),
  Cues(Vec<TranslateCue>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TranslateCue {
  pub(super) start_ms: u32,
  pub(super) end_ms: u32,
  pub(super) speaker: Option<u32>,
  pub(super) text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TranslateJsonRequest {
  pub(super) to: String,
  pub(super) source: Option<String>,
  pub(super) context: Option<String>,
  pub(super) glossary: Vec<(String, String)>,
  pub(super) payload: TranslatePayload,
}

pub(super) fn translate_mode(
  content_type: &str,
  format: Option<&str>,
  body: &[u8],
) -> TranslateHttpMode {
  if let Some(format) = format {
    return match format.to_ascii_lowercase().as_str() {
      "srt" => TranslateHttpMode::Srt,
      "vtt" => TranslateHttpMode::Vtt,
      "txt" | "text" => TranslateHttpMode::Text,
      _ => TranslateHttpMode::Json,
    };
  }
  let ct = content_type.split(';').next().unwrap_or_default().trim().to_ascii_lowercase();
  match ct.as_str() {
    "text/vtt" => return TranslateHttpMode::Vtt,
    "application/x-subrip" => return TranslateHttpMode::Srt,
    "text/plain" => return TranslateHttpMode::Text,
    _ => {}
  }
  if ct.starts_with("application/json") {
    return TranslateHttpMode::Json;
  }
  let trimmed = body.iter().copied().find(|b| !b.is_ascii_whitespace());
  if trimmed == Some(b'{') {
    return TranslateHttpMode::Json;
  }
  if body.starts_with(b"WEBVTT") {
    return TranslateHttpMode::Vtt;
  }
  // Fallback: JSON is the default for /translate when ambiguous.
  TranslateHttpMode::Json
}

pub(super) fn parse_translate_json(body: &[u8], query: &str) -> Res<TranslateJsonRequest> {
  let value: serde_json::Value =
    serde_json::from_slice(body).map_err(|e| fail(400, format!("invalid JSON body: {e}")))?;
  let obj =
    value.as_object().ok_or_else(|| fail(400, "POST /translate JSON body must be an object"))?;

  let to = json_string(obj, "to")
    .or_else(|| query_value(query, "to"))
    .filter(|v| !v.is_empty())
    .ok_or_else(|| fail(400, "POST /translate needs a non-empty \"to\" language"))?;
  let source =
    json_string(obj, "source").or_else(|| query_value(query, "source")).filter(|v| !v.is_empty());
  let context = json_string(obj, "context").filter(|v| !v.is_empty());

  let mut glossary = Vec::new();
  if let Some(value) = obj.get("glossary") {
    parse_json_glossary(value, &mut glossary)?;
  } else if let Some(raw) = query_value(query, "glossary").filter(|v| !v.is_empty()) {
    translate::parse_glossary(&raw, &mut glossary).map_err(|e| fail(400, format!("{e:#}")))?;
  }

  let has_text = obj.contains_key("text");
  let has_texts = obj.contains_key("texts");
  let has_cues = obj.contains_key("cues");
  let count = usize::from(has_text) + usize::from(has_texts) + usize::from(has_cues);
  if count == 0 {
    return Err(fail(400, "POST /translate needs one of \"text\", \"texts\", or \"cues\""));
  }
  if count > 1 {
    return Err(fail(400, "POST /translate takes only one of \"text\", \"texts\", or \"cues\""));
  }

  let payload = if has_text {
    let text = obj
      .get("text")
      .and_then(serde_json::Value::as_str)
      .ok_or_else(|| fail(400, "\"text\" must be a string"))?;
    TranslatePayload::Text(text.to_string())
  } else if has_texts {
    let arr = obj
      .get("texts")
      .and_then(serde_json::Value::as_array)
      .ok_or_else(|| fail(400, "\"texts\" must be an array of strings"))?;
    let mut texts = Vec::with_capacity(arr.len());
    for (i, value) in arr.iter().enumerate() {
      let text =
        value.as_str().ok_or_else(|| fail(400, format!("\"texts[{i}]\" must be a string")))?;
      texts.push(text.to_string());
    }
    TranslatePayload::Texts(texts)
  } else {
    let arr = obj
      .get("cues")
      .and_then(serde_json::Value::as_array)
      .ok_or_else(|| fail(400, "\"cues\" must be an array of cue objects"))?;
    let mut cues = Vec::with_capacity(arr.len());
    for (i, value) in arr.iter().enumerate() {
      cues.push(parse_translate_cue(value, i)?);
    }
    TranslatePayload::Cues(cues)
  };

  Ok(TranslateJsonRequest { to, source, context, glossary, payload })
}

fn json_string(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<String> {
  obj.get(key).and_then(serde_json::Value::as_str).map(str::to_string)
}

fn parse_json_glossary(value: &serde_json::Value, out: &mut Vec<(String, String)>) -> Res<()> {
  let arr = value.as_array().ok_or_else(|| {
    fail(400, "\"glossary\" must be an array of \"SRC=DST\" strings or [src, dst] pairs")
  })?;
  for (i, item) in arr.iter().enumerate() {
    if let Some(s) = item.as_str() {
      translate::parse_glossary(s, out).map_err(|e| fail(400, format!("glossary[{i}]: {e:#}")))?;
      continue;
    }
    let pair = item.as_array().ok_or_else(|| {
      fail(400, format!("glossary[{i}] must be a \"SRC=DST\" string or a [src, dst] pair"))
    })?;
    if pair.len() != 2 {
      return Err(fail(400, format!("glossary[{i}] must have exactly two items: [src, dst]")));
    }
    let src =
      pair[0].as_str().ok_or_else(|| fail(400, format!("glossary[{i}][0] must be a string")))?;
    let dst =
      pair[1].as_str().ok_or_else(|| fail(400, format!("glossary[{i}][1] must be a string")))?;
    let (src, dst) = (src.trim(), dst.trim());
    if src.is_empty() || dst.is_empty() {
      return Err(fail(400, format!("glossary[{i}] has an empty term")));
    }
    if let Some(existing) = out.iter_mut().find(|(k, _)| k == src) {
      existing.1 = dst.to_string();
    } else {
      out.push((src.to_string(), dst.to_string()));
    }
  }
  Ok(())
}

fn parse_translate_cue(value: &serde_json::Value, i: usize) -> Res<TranslateCue> {
  let obj = value.as_object().ok_or_else(|| fail(400, format!("cues[{i}] must be an object")))?;
  let start_ms = json_u32(obj, "start_ms")
    .ok_or_else(|| fail(400, format!("cues[{i}].start_ms must be a non-negative integer")))?;
  let end_ms = json_u32(obj, "end_ms")
    .ok_or_else(|| fail(400, format!("cues[{i}].end_ms must be a non-negative integer")))?;
  let speaker = match obj.get("speaker") {
    None | Some(serde_json::Value::Null) => None,
    Some(v) => Some(v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| {
      fail(400, format!("cues[{i}].speaker must be a non-negative integer or null"))
    })?),
  };
  let text = obj
    .get("text")
    .and_then(serde_json::Value::as_str)
    .ok_or_else(|| fail(400, format!("cues[{i}].text must be a string")))?
    .to_string();
  Ok(TranslateCue { start_ms, end_ms, speaker, text })
}

fn json_u32(obj: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<u32> {
  obj.get(key).and_then(serde_json::Value::as_u64).and_then(|n| u32::try_from(n).ok())
}

/// Request parameters for transcribing and translating a buffered audio clip.
pub(super) struct TranslateJob {
  pub(super) model: Arc<Loaded>,
  pub(super) pcm: Vec<f32>,
  pub(super) options: wavo::Options,
  pub(super) window: Window,
  pub(super) format: ResponseFormat,
  pub(super) speakers: Speakers,
  pub(super) translate_info: &'static ModelInfo,
  pub(super) target: String,
  pub(super) glossary: Vec<(String, String)>,
  pub(super) channel_selection: Option<audio::ChannelSelection>,
  pub(super) separator: Option<(Arc<wavo::Separator>, Cow<'static, str>)>,
}

/// Target language, glossary, and ASR timing attached to a translated [`Report`].
pub(super) struct TranslateSpec<'a> {
  pub(super) target: &'a str,
  pub(super) glossary: &'a [(String, String)],
  pub(super) asr_ms: u128,
}

pub(super) fn reply_translate(
  batch: &Arc<ShortBatcher>,
  job: TranslateJob,
  load: impl FnOnce() -> Res<Arc<wavo::Translator>> + Send + 'static,
) -> Res<Reply> {
  let TranslateJob {
    model: m,
    pcm,
    options: o,
    window,
    format,
    speakers,
    translate_info,
    target,
    glossary,
    channel_selection,
    separator,
  } = job;
  let samples = if separator.is_some() {
    ((pcm.len() as u64).saturating_mul(16_000) / super::transcribe::SEPARATION_SAMPLE_RATE as u64)
      as usize
  } else {
    pcm.len()
  };
  let diarize = speakers.is_diarized();
  let cluster = speakers.cluster().cloned();
  let diarizer = match speakers {
    Speakers::External { diarizer, .. } => Some(diarizer),
    Speakers::None | Speakers::Native { .. } => None,
  };
  let (pcm, separation, turns, mut t, starts, asr_ms, m, o) =
    batch.run_value(m.info, samples, move |_| {
      let (pcm, separation) = match separator {
        Some((sep, sep_name)) => {
          let (speech, meta) = separate_pcm(&sep, &sep_name, pcm)?;
          (speech, Some(meta))
        }
        None => (pcm, None),
      };
      let turns = diarize_pcm(diarizer.as_deref(), &pcm)?;
      let t_asr = Instant::now();
      let (t, starts) = transcribe_pcm(&m, &pcm, &o, window)?;
      let asr_ms = t_asr.elapsed().as_millis();
      Ok((pcm, separation, turns, t, starts, asr_ms, m, o))
    })?;
  // CPU clustering runs after the lane is released, before the translator loads.
  let (clustered, profiles) = cluster_transcript(
    &mut t,
    &pcm,
    turns.as_deref(),
    cluster.as_ref().map(|c| c.embedder.as_ref()),
    cluster.as_ref().is_some_and(|c| c.include_embeddings),
  )?;
  let turns = if clustered.is_some() { turns } else { None };
  let ms = (pcm.len() / 16) as u32;
  // The audio is no longer needed: free it before the translation model loads.
  drop(pcm);
  batch.run(translate_info, samples, move |_| {
    let report = Report {
      diarize,
      turns: turns.as_deref(),
      profiles: profiles.as_deref(),
      channel_selection: channel_selection.as_ref(),
      separation: separation.as_ref(),
      ..Report::new(&m, t, &starts, ms, &o)
    };
    reply_translate_report(
      report,
      format,
      TranslateSpec { target: &target, glossary: &glossary, asr_ms },
      load,
    )
  })
}

/// Translates `report`'s transcript and renders it into `format` via [`Report::render`].
pub(super) fn reply_translate_report(
  mut report: Report<'_>,
  format: ResponseFormat,
  spec: TranslateSpec<'_>,
  load: impl FnOnce() -> Res<Arc<wavo::Translator>>,
) -> Res<Reply> {
  let translator = load()?;
  let m = report.model;
  let ms = report.ms;
  if report.diarize {
    if report.transcript.utterances.is_empty() {
      report.transcript.utterances = report.transcript.utterances(report.turns.unwrap_or_default());
    }
    if !m.timed && !m.model.has_speakers() {
      output::stretch(&mut report.transcript.utterances, ms);
    }
  }
  let input_cues = if !report.transcript.utterances.is_empty() {
    Vec::new()
  } else {
    subtitles::cues(&report.transcript.tokens, report.starts, ms, m.timed)
  };
  let cue_count = if !report.transcript.utterances.is_empty() {
    report.transcript.utterances.len()
  } else {
    input_cues.len()
  };
  let t_tr = Instant::now();
  let translated = translate::transcript(
    &report.transcript,
    &input_cues,
    &translator,
    spec.target,
    report.options.language.as_deref(),
    spec.glossary,
  )
  .map_err(|e| fail(500, format!("translating: {e:#}")))?;
  let tr_ms = t_tr.elapsed().as_millis();

  let rendered = Report {
    translation: Some(Translation {
      target: spec.target,
      text: &translated.text,
      utterances: &translated.utterances,
      cues: &translated.cues,
      cue_count,
      asr_ms: spec.asr_ms,
      tr_ms,
    }),
    ..report
  };
  Ok(rendered.render(format))
}

impl Server {
  /// `POST /translate`: translate plain text, JSON cue arrays, or raw SRT/VTT subtitle files with
  /// the server's lazy `--translate-model`. JSON mode is selected by `application/json` or a body
  /// starting with `{` when no subtitle/text format is requested; subtitle/plain-text mode is
  /// selected by `?format=` or a text/subtitle content type. Bad requests fail before loading the
  /// translator.
  pub(super) fn translate_http(
    &self,
    head: &Head,
    r: &mut impl BufRead,
    w: &mut impl Write,
  ) -> Res<Reply> {
    let body = http::body(r, w, head, MAX_BODY)?;
    let content_type = head.header("content-type").unwrap_or_default();
    let format = http::query(&head.query, "format").map(unescape_query).filter(|v| !v.is_empty());
    let mode = translate_mode(content_type, format.as_deref(), &body);
    match mode {
      TranslateHttpMode::Json => self.translate_json(head, &body),
      TranslateHttpMode::Text => self.translate_plain(head, &body, "txt"),
      TranslateHttpMode::Srt => self.translate_plain(head, &body, "srt"),
      TranslateHttpMode::Vtt => self.translate_plain(head, &body, "vtt"),
    }
  }

  fn translate_json(&self, head: &Head, body: &[u8]) -> Res<Reply> {
    let req = parse_translate_json(body, &head.query)?;
    let translator = self.translator()?;
    let to = req.to.clone();
    match req.payload {
      TranslatePayload::Text(text) => {
        let mut opts = wavo::TranslateOptions::new(&to).glossary(req.glossary);
        if let Some(source) = req.source.as_deref() {
          opts = opts.source(source);
        }
        if let Some(context) = req.context.as_deref() {
          opts = opts.context(context);
        }
        let t = Instant::now();
        let translated = translator
          .translate_with(&text, &opts)
          .map_err(|e| fail(500, format!("translating: {e}")))?;
        let body = serde_json::json!({"language": to, "text": translated}).to_string() + "\n";
        let note = format!("{to}, 1 text: {} ms", t.elapsed().as_millis());
        Ok(Reply { content_type: JSON, body, note })
      }
      TranslatePayload::Texts(texts) => {
        let mut opts = wavo::TranslateOptions::new(&to).glossary(req.glossary);
        if let Some(source) = req.source.as_deref() {
          opts = opts.source(source);
        }
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let t = Instant::now();
        let translated = translator
          .translate_batch_with(&refs, &opts)
          .map_err(|e| fail(500, format!("translating: {e}")))?;
        let body = serde_json::json!({"language": to, "texts": translated}).to_string() + "\n";
        let note = format!("{to}, {} texts: {} ms", texts.len(), t.elapsed().as_millis());
        Ok(Reply { content_type: JSON, body, note })
      }
      TranslatePayload::Cues(cues) => {
        let mut tr = wavo::Transcript::default();
        tr.utterances = cues
          .into_iter()
          .map(|c| {
            let mut u = wavo::Utterance::default();
            u.start_ms = c.start_ms;
            u.end_ms = c.end_ms;
            u.speaker = c.speaker;
            u.text = c.text;
            u
          })
          .collect();
        let cue_count = tr.utterances.len();
        let t = Instant::now();
        let out =
          translate::transcript(&tr, &[], &translator, &to, req.source.as_deref(), &req.glossary)
            .map_err(|e| fail(500, format!("translating: {e:#}")))?;
        let cues_json: Vec<serde_json::Value> = out
          .utterances
          .iter()
          .map(|u| {
            serde_json::json!({
              "start_ms": u.start_ms,
              "end_ms": u.end_ms,
              "speaker": u.speaker,
              "text": u.text,
            })
          })
          .collect();
        let body = serde_json::json!({"language": to, "text": out.text, "cues": cues_json})
          .to_string()
          + "\n";
        let note = format!("{to}, {cue_count} cues: {} ms", t.elapsed().as_millis());
        Ok(Reply { content_type: JSON, body, note })
      }
    }
  }

  fn translate_plain(&self, head: &Head, body: &[u8], format: &str) -> Res<Reply> {
    let to = query_value(&head.query, "to").filter(|v| !v.is_empty());
    let Some(to) = to else {
      return Err(fail(400, "POST /translate needs ?to=<language>"));
    };
    let source = query_value(&head.query, "source").filter(|v| !v.is_empty());
    let mut glossary = Vec::new();
    if let Some(raw) = query_value(&head.query, "glossary").filter(|v| !v.is_empty()) {
      translate::parse_glossary(&raw, &mut glossary).map_err(|e| fail(400, format!("{e:#}")))?;
    }
    let body_str = String::from_utf8_lossy(body).into_owned();
    let translator = self.translator()?;

    match format {
      "srt" | "vtt" => {
        let cues = crate::eval_cli::parse_srt_timings(&body_str);
        let mut tr = wavo::Transcript::default();
        tr.utterances = cues
          .into_iter()
          .map(|(start_ms, end_ms, text)| {
            let mut u = wavo::Utterance::default();
            u.start_ms = start_ms;
            u.end_ms = end_ms;
            u.speaker = None;
            u.text = text;
            u
          })
          .collect();
        let cue_count = tr.utterances.len();
        let t = Instant::now();
        let out = translate::transcript(&tr, &[], &translator, &to, source.as_deref(), &glossary)
          .map_err(|e| fail(500, format!("translating: {e:#}")))?;
        let (content_type, body) = if format == "vtt" {
          ("text/vtt; charset=utf-8", subtitles::vtt(&out.cues))
        } else {
          (TEXT, subtitles::srt(&out.cues))
        };
        let note = format!("{to}, {cue_count} cues: {} ms", t.elapsed().as_millis());
        Ok(Reply { content_type, body, note })
      }
      _ => {
        let mut opts = wavo::TranslateOptions::new(&to).glossary(glossary);
        if let Some(source) = source.as_deref() {
          opts = opts.source(source);
        }
        let t = Instant::now();
        let translated = translator
          .translate_with(&body_str, &opts)
          .map_err(|e| fail(500, format!("translating: {e}")))?;
        let note = format!("{to}, 1 text: {} ms", t.elapsed().as_millis());
        Ok(Reply { content_type: TEXT, body: translated, note })
      }
    }
  }
}
