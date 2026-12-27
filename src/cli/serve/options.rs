// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use wavo::hub::ModelInfo;

use super::route::{check_language, same_model};
use super::slots::Loaded;
use super::speaker_context::check_speaker_context_opts;
use super::{
  ASR_FORMATS, FORMATS, HOTWORDS_FIELD, MAX_FIELD, MAX_HOTWORDS, MAX_SPEAKER_CONTEXT,
  SPEAKER_CONTEXT_FIELD, Server, Used,
};
use crate::audio;
#[cfg(test)]
use crate::http::Head;
use crate::http::{self, Res, fail};

/// Output format requested for transcription or translation responses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResponseFormat {
  Json,
  Text,
  Srt,
  Vtt,
  VerboseJson,
  DiarizedJson,
}

impl ResponseFormat {
  /// Parses OpenAI's `response_format` field (empty or omitted defaults to `json`).
  pub(super) fn parse_openai(raw: Option<&str>) -> Res<Self> {
    match raw.filter(|f| !f.is_empty()).unwrap_or("json") {
      "json" => Ok(Self::Json),
      "text" => Ok(Self::Text),
      "srt" => Ok(Self::Srt),
      "vtt" => Ok(Self::Vtt),
      "verbose_json" => Ok(Self::VerboseJson),
      "diarized_json" => Ok(Self::DiarizedJson),
      other => {
        let formats = FORMATS.join(", ");
        Err(fail(400, format!("response_format {other:?} is not one of {formats}")))
      }
    }
  }

  /// Parses whisper-asr-webservice's `output` query parameter (empty or omitted defaults to `txt`).
  pub(super) fn parse_asr(raw: Option<&str>) -> Res<Self> {
    let output = raw.filter(|f| !f.is_empty()).unwrap_or("txt");
    let Some(&(_, format)) = ASR_FORMATS.iter().find(|f| f.0 == output) else {
      return Err(fail(
        400,
        format!("output {output:?} is not one of txt, srt, vtt, json, verbose_json, diarized_json"),
      ));
    };
    Self::parse_openai(Some(format))
  }

  pub(super) fn is_diarized(self) -> bool {
    self == Self::DiarizedJson
  }
}

/// Requested transcription windowing mode, replacing `0` and `u32::MAX` sentinels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Window {
  /// Use the model's default window length.
  Auto,
  /// Transcribe the whole audio in a single pass (`window_ms=0` or `u32::MAX`).
  Whole,
  /// Transcribe in windows of the given non-zero length in milliseconds.
  Ms(NonZeroU32),
}

impl Window {
  pub(super) fn from_raw_ms(raw: Option<u32>) -> Self {
    match raw {
      None => Self::Auto,
      Some(0 | u32::MAX) => Self::Whole,
      Some(ms) => Self::Ms(NonZeroU32::new(ms).expect("0 handled above")),
    }
  }

  pub(super) fn parse(window_ms: Option<&str>, segment: Option<&str>) -> Res<Self> {
    parse_window(window_ms, segment).map(Self::from_raw_ms)
  }

  /// Value passed to `split::transcribe` (which maps `0` to `u32::MAX` for single-pass).
  pub(super) fn segment_ms(self) -> Option<u32> {
    match self {
      Self::Auto => None,
      Self::Whole => Some(0),
      Self::Ms(ms) => Some(ms.get()),
    }
  }

  /// Value passed to `wavo::Options::window_ms` on streaming paths.
  pub(super) fn stream_ms(self) -> Option<u32> {
    match self {
      Self::Auto => None,
      Self::Whole => Some(u32::MAX),
      Self::Ms(ms) => Some(ms.get()),
    }
  }

  pub(super) fn is_whole(self) -> bool {
    self == Self::Whole
  }

  pub(super) fn fits_single(self, samples: usize) -> bool {
    match self {
      Self::Auto | Self::Whole => true,
      Self::Ms(ms) => (ms.get() as usize).saturating_mul(16) >= samples,
    }
  }
}

/// Speaker options requested by the caller before model selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SpeakerRequest {
  None,
  /// `include_embeddings=true` seen before `file` before `response_format` arrived.
  /// Always rejected if still present after parsing all fields.
  PendingEmbeddings,
  Diarize {
    include_embeddings: bool,
    speaker_context: Option<String>,
  },
}

impl SpeakerRequest {
  pub(super) fn is_diarized(&self) -> bool {
    matches!(self, Self::Diarize { .. })
  }

  pub(super) fn include_embeddings(&self) -> bool {
    match self {
      Self::None => false,
      Self::PendingEmbeddings => true,
      Self::Diarize { include_embeddings, .. } => *include_embeddings,
    }
  }

  pub(super) fn speaker_context(&self) -> Option<&str> {
    match self {
      Self::Diarize { speaker_context, .. } => speaker_context.as_deref(),
      Self::None | Self::PendingEmbeddings => None,
    }
  }
}

/// Loaded clustering and profile-matching state for a diarized request.
#[derive(Clone)]
pub(super) struct SpeakerCluster {
  pub(super) embedder: Arc<wavo::SpeakerEmbedder>,
  pub(super) include_embeddings: bool,
  pub(super) context: Option<Arc<wavo::ValidatedDictionary>>,
}

/// Resolved speaker pipeline after model selection.
#[derive(Clone)]
pub(super) enum Speakers {
  None,
  Native { cluster: Option<SpeakerCluster> },
  External { diarizer: Arc<wavo::Diarizer>, cluster: Option<SpeakerCluster> },
}

impl Speakers {
  pub(super) fn from_parts(
    diarize: bool,
    has_native_speakers: bool,
    diarizer: Option<Arc<wavo::Diarizer>>,
    cluster: Option<SpeakerCluster>,
  ) -> Self {
    if !diarize {
      return Self::None;
    }
    if has_native_speakers {
      return Self::Native { cluster };
    }
    let diarizer = diarizer.expect("non-native diarization requires an external diarizer");
    Self::External { diarizer, cluster }
  }

  pub(super) fn is_diarized(&self) -> bool {
    !matches!(self, Self::None)
  }

  pub(super) fn cluster(&self) -> Option<&SpeakerCluster> {
    match self {
      Self::None => None,
      Self::Native { cluster } | Self::External { cluster, .. } => cluster.as_ref(),
    }
  }

  pub(super) fn diarizer(&self) -> Option<&Arc<wavo::Diarizer>> {
    match self {
      Self::External { diarizer, .. } => Some(diarizer),
      Self::None | Self::Native { .. } => None,
    }
  }

  pub(super) fn is_batchable(&self) -> bool {
    matches!(self, Self::None | Self::Native { cluster: None })
  }
}

/// Server-level defaults applied when a request omits `vad` or `clean`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RequestDefaults {
  pub(super) vad: bool,
  pub(super) clean: bool,
}

enum FieldSource<'a> {
  Form(&'a [(String, Vec<u8>)]),
  Query(&'a str),
}

impl FieldSource<'_> {
  fn field(&self, name: &str) -> Res<Option<String>> {
    match self {
      Self::Form(fields) => form_field(fields, name),
      Self::Query(query) => Ok(query_value(query, name)),
    }
  }

  fn text(&self, name: &str, max: usize) -> Res<Option<String>> {
    match self {
      Self::Form(fields) => form_text(fields, name, max),
      Self::Query(query) => Ok(query_value(query, name)),
    }
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SecondPass {
  Recover,
  Candidates(wavo::overlap::Model),
}

impl SecondPass {
  pub(super) fn field(self) -> &'static str {
    match self {
      Self::Recover => "speaker_recovery",
      Self::Candidates(_) => "overlap_model",
    }
  }
}

/// Parsed transcription request options shared across `POST /v1/audio/transcriptions` and
/// `POST /asr`, as well as the pre-file multipart subset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TranscribeRequest {
  pub(super) model: String,
  pub(super) language: Option<String>,
  /// Raw `hotwords` field (`None` when omitted; `Some("")` clears server defaults).
  pub(super) hotwords: Option<String>,
  pub(super) parakeet_recovery: bool,
  pub(super) clean: bool,
  pub(super) vad: bool,
  pub(super) window: Window,
  pub(super) channel: audio::ChannelMode,
  pub(super) separate: bool,
  pub(super) second_pass: Option<SecondPass>,
  pub(super) format: ResponseFormat,
  pub(super) speakers: SpeakerRequest,
  pub(super) stream_true: bool,
}

impl TranscribeRequest {
  /// Parses the pre-file subset of a `POST /v1/audio/transcriptions` multipart form, deferring
  /// cross-field rejections that depend on fields arriving after `file` (such as
  /// `response_format=diarized_json` after `include_embeddings=true`).
  pub(super) fn from_form_pre_file(
    seen: &[(String, Vec<u8>)],
    defaults: RequestDefaults,
  ) -> Res<Self> {
    Self::parse(FieldSource::Form(seen), defaults, false, true, true)
  }

  /// Parses and validates all `POST /v1/audio/transcriptions` multipart form fields.
  pub(super) fn from_form(
    fields: &[(String, Vec<u8>)],
    defaults: RequestDefaults,
    embeddings_before_file: bool,
    context_before_file: bool,
  ) -> Res<Self> {
    let req = Self::parse(FieldSource::Form(fields), defaults, false, false, context_before_file)?;
    req.finalize_form(embeddings_before_file, context_before_file)?;
    Ok(req)
  }

  /// Parses and validates `POST /asr` query parameters.
  pub(super) fn from_query(query: &str, defaults: RequestDefaults) -> Res<Self> {
    let req = Self::parse(FieldSource::Query(query), defaults, true, false, true)?;
    req.validate_recovery()?;
    if req.vad && req.window.is_whole() {
      return Err(fail(
        400,
        "window_ms=0 runs one pass, and vad=true cuts the audio: drop one of them",
      ));
    }
    Ok(req)
  }

  fn parse(
    src: FieldSource<'_>,
    defaults: RequestDefaults,
    is_asr: bool,
    pre_file: bool,
    context_before_file: bool,
  ) -> Res<Self> {
    let format = if is_asr {
      ResponseFormat::parse_asr(src.field("output")?.as_deref())?
    } else {
      ResponseFormat::parse_openai(src.field("response_format")?.as_deref())?
    };
    let stream_true = !is_asr && src.field("stream")?.is_some_and(|s| s == "true");
    let channel = parse_channel(src.field("channel")?.as_deref())?;
    let separate = parse_bool("separate", src.field("separate")?.as_deref())?.unwrap_or(false);
    let vad = parse_bool("vad", src.field("vad")?.as_deref())?.unwrap_or(defaults.vad);
    let window =
      Window::parse(src.field("window_ms")?.as_deref(), src.field("segment")?.as_deref())?;
    let clean = parse_bool("clean", src.field("clean")?.as_deref())?.unwrap_or(defaults.clean);
    let language = src.field("language")?.filter(|l| !l.is_empty());
    let hotwords = src.text(HOTWORDS_FIELD, MAX_HOTWORDS)?;
    let parakeet_recovery =
      parse_bool("parakeet_recovery", src.field("parakeet_recovery")?.as_deref())?.unwrap_or(false);
    let model = src.field("model")?.unwrap_or_default();
    let speaker_recovery =
      parse_bool("speaker_recovery", src.field("speaker_recovery")?.as_deref())?.unwrap_or(false);
    let second_pass = match (speaker_recovery, src.field("overlap_model")?.as_deref()) {
      (false, None) => None,
      (true, None) => Some(SecondPass::Recover),
      (true, Some(_)) => return Err(fail(400, "choose either speaker_recovery or overlap_model")),
      (false, Some("multitalker")) => {
        Some(SecondPass::Candidates(wavo::overlap::Model::MultiTalker))
      }
      (false, Some("dicow")) => Some(SecondPass::Candidates(wavo::overlap::Model::DiCoW)),
      (false, Some(_)) => return Err(fail(400, "overlap_model must be multitalker or dicow")),
    };
    let diarize_flag = parse_bool("diarize", src.field("diarize")?.as_deref())?.unwrap_or(false);
    let explicit_embeddings =
      parse_bool("include_embeddings", src.field("include_embeddings")?.as_deref())?;
    let raw_context =
      if is_asr { None } else { src.text(SPEAKER_CONTEXT_FIELD, MAX_SPEAKER_CONTEXT)? };
    let format_label = if is_asr { "output" } else { "response_format" };
    let speakers = if !pre_file && stream_true {
      // Preserve stream=true error precedence over speaker option checks on full form parse.
      SpeakerRequest::None
    } else {
      parse_speaker_request(
        format,
        diarize_flag,
        explicit_embeddings,
        raw_context,
        format_label,
        pre_file,
        context_before_file,
      )?
    };
    Ok(Self {
      model,
      language,
      hotwords,
      parakeet_recovery,
      clean,
      vad,
      window,
      channel,
      separate,
      second_pass,
      format,
      speakers,
      stream_true,
    })
  }

  fn validate_recovery(&self) -> Res<()> {
    if let Some(pass) = self.second_pass
      && (!self.format.is_diarized() || self.language.as_deref() != Some("en"))
    {
      return Err(fail(400, format!("{} requires diarized_json and language=en", pass.field())));
    }
    Ok(())
  }

  /// Validates cross-field rules that require the complete multipart form (reusing a pre-file
  /// parse when no fields followed `file`).
  pub(super) fn finalize_form(
    &self,
    embeddings_before_file: bool,
    context_before_file: bool,
  ) -> Res<()> {
    if self.stream_true {
      return Err(fail(400, "stream=true is not supported: the response holds the whole text"));
    }
    self.validate_recovery()?;
    if matches!(self.speakers, SpeakerRequest::PendingEmbeddings) {
      return Err(fail(400, "include_embeddings requires response_format=diarized_json"));
    }
    if self.speakers.speaker_context().is_some() {
      check_speaker_context_opts(self.format, None, context_before_file)?;
    }
    if self.speakers.include_embeddings() && !self.format.is_diarized() {
      return Err(fail(400, "include_embeddings requires response_format=diarized_json"));
    }
    if self.speakers.include_embeddings()
      && self.speakers.speaker_context().is_none()
      && !embeddings_before_file
    {
      return Err(fail(400, "include_embeddings must be sent before file"));
    }
    Ok(())
  }

  /// Builds `wavo::Options` using `default_hotwords` when the request omitted `hotwords`.
  pub(super) fn to_options(&self, default_hotwords: &[String]) -> wavo::Options {
    let mut options = wavo::Options::default();
    options.language = self.language.clone();
    options.hotwords = resolve_hotwords(self.hotwords.as_deref(), default_hotwords);
    options.clean = self.clean;
    options.parakeet_recovery = self.parakeet_recovery;
    options
  }
}

fn parse_speaker_request(
  format: ResponseFormat,
  diarize_flag: bool,
  explicit_embeddings: Option<bool>,
  raw_context: Option<String>,
  format_label: &str,
  pre_file: bool,
  context_before_file: bool,
) -> Res<SpeakerRequest> {
  let diarize = diarize_flag || format.is_diarized();
  if let Some(raw) = raw_context {
    if !pre_file {
      check_speaker_context_opts(format, explicit_embeddings, context_before_file)?;
    } else if format.is_diarized() && explicit_embeddings == Some(false) {
      return Err(fail(400, "speaker_context conflicts with include_embeddings=false"));
    }
    return Ok(SpeakerRequest::Diarize { include_embeddings: true, speaker_context: Some(raw) });
  }
  let include_embeddings = explicit_embeddings.unwrap_or(false);
  if include_embeddings && !format.is_diarized() && !pre_file {
    return Err(fail(400, format!("include_embeddings requires {format_label}=diarized_json")));
  }
  if diarize {
    Ok(SpeakerRequest::Diarize { include_embeddings, speaker_context: None })
  } else if include_embeddings {
    Ok(SpeakerRequest::PendingEmbeddings)
  } else {
    Ok(SpeakerRequest::None)
  }
}

fn resolve_hotwords(raw: Option<&str>, default: &[String]) -> Vec<String> {
  match raw {
    Some(terms) => {
      let mut list = Vec::new();
      crate::add_terms(&mut list, &terms.replace(',', "\n"));
      list
    }
    None => default.to_vec(),
  }
}

/// True when the parsed pre-file options require buffering the full PCM before transcribing.
pub(super) fn upload_needs_full_audio(req: &TranscribeRequest) -> bool {
  if req.window.is_whole() || req.vad || req.channel != audio::ChannelMode::Mix || req.separate {
    return true;
  }
  // Models with native speakers (MOSS) capture a bounded clean-span reservoir while streaming;
  // `stream_start` still falls back to buffering for models without native speakers.
  false
}

/// A duration such as `30s`, `10m` or `1h`; a plain number is seconds.
pub(super) fn duration(s: &str) -> Option<Duration> {
  let mut units = [("s", 1), ("m", 60), ("h", 3600)].into_iter();
  let (n, secs) = units.find_map(|(u, secs)| Some((s.strip_suffix(u)?, secs))).unwrap_or((s, 1));
  n.parse::<u64>().ok()?.checked_mul(secs).map(Duration::from_secs)
}

/// Compares the effective options parsed from all form fields (pre- and post-`file`) against
/// what a started stream already used, returning 400 when any effective choice changed.
pub(super) fn check_streamed_effective(
  used: &Used,
  model: &ModelInfo,
  speakers: bool,
  takes_language: bool,
  languages: &[String],
  req: &TranscribeRequest,
  routed: Option<&ModelInfo>,
) -> Res<()> {
  let change = |what: &str| {
    fail(
      400,
      format!(
        "{what} came after the audio: send form fields before file, or use POST /asr query params"
      ),
    )
  };
  if req.vad {
    return Err(change("vad=true"));
  }
  if req.separate {
    return Err(change("separate=true"));
  }
  if req.window != used.window {
    return Err(change("window_ms/segment"));
  }
  if req.parakeet_recovery != used.parakeet_recovery {
    return Err(change("parakeet_recovery"));
  }
  if req.clean != used.clean {
    return Err(change("clean"));
  }
  if let Some(routed) = routed {
    if routed != model {
      return Err(change("model"));
    }
  } else if !req.model.is_empty() && !same_model(model, &req.model) {
    return Err(change("model"));
  }
  if req.language != used.language {
    if takes_language {
      return Err(change("language"));
    }
    check_language(model.name, languages, req.language.as_deref())?;
  }
  if req.hotwords != used.hotwords {
    return Err(change("hotwords"));
  }
  if req.speakers.is_diarized() && !speakers {
    return Err(change("diarize"));
  }
  Ok(())
}

/// Clones `options` for rolling streaming inference, clearing `language` when the model detects
/// language itself (matching `transcribe_pcm`, while leaving `options.language` for the reply).
pub(super) fn stream_options(
  model: &Loaded,
  options: &wavo::Options,
  window: Window,
) -> wavo::Options {
  let mut o = options.clone();
  o.window_ms = window.stream_ms();
  if o.language.is_some() && !model.model.takes_language() {
    o.language = None;
  }
  o
}

/// Parses the optional `channel` query parameter (`mix`, `center`, or `auto-center`).
#[cfg(test)]
pub(super) fn channel_mode(head: &Head) -> Res<audio::ChannelMode> {
  parse_channel(http::query(&head.query, "channel"))
}

/// Parses an optional `channel` value (`mix`, `center`, or `auto-center`).
pub(super) fn parse_channel(value: Option<&str>) -> Res<audio::ChannelMode> {
  match value.filter(|v| !v.is_empty()) {
    None | Some("mix") => Ok(audio::ChannelMode::Mix),
    Some("center") => Ok(audio::ChannelMode::Center),
    Some("auto-center") => Ok(audio::ChannelMode::AutoCenter),
    Some(other) => {
      Err(fail(400, format!("channel {other:?} is not one of mix, center, auto-center")))
    }
  }
}

/// Parses an explicit non-empty `channel` multipart form field, returning `None` when omitted.
pub(super) fn parse_form_channel(fields: &[(String, Vec<u8>)]) -> Res<Option<audio::ChannelMode>> {
  match form_field(fields, "channel")?.as_deref().filter(|v| !v.is_empty()) {
    None => Ok(None),
    Some(v) => parse_channel(Some(v)).map(Some),
  }
}

/// Resolves `channel` across optional query and form values, rejecting conflicts.
pub(super) fn resolve_channel(
  query: Option<audio::ChannelMode>,
  form: Option<audio::ChannelMode>,
) -> Res<audio::ChannelMode> {
  match (query, form) {
    (Some(q), Some(f)) if q != f => {
      Err(fail(400, "channel query parameter conflicts with the channel form field"))
    }
    (Some(q), _) => Ok(q),
    (None, Some(f)) => Ok(f),
    (None, None) => Ok(audio::ChannelMode::Mix),
  }
}

/// Parses an explicit non-empty `separate` multipart form field, returning `None` when omitted.
pub(super) fn parse_form_separate(fields: &[(String, Vec<u8>)]) -> Res<Option<bool>> {
  parse_bool("separate", form_field(fields, "separate")?.as_deref())
}

/// Resolves `separate` across optional query and form values, rejecting conflicts.
pub(super) fn resolve_separate(query: Option<bool>, form: Option<bool>) -> Res<bool> {
  match (query, form) {
    (Some(q), Some(f)) if q != f => {
      Err(fail(400, "separate query parameter conflicts with the separate form field"))
    }
    (Some(q), _) => Ok(q),
    (None, Some(f)) => Ok(f),
    (None, None) => Ok(false),
  }
}

/// The extension of a form file's name, a hint at its format.
pub(super) fn extension(filename: Option<&str>) -> Option<&str> {
  filename.map(Path::new).and_then(Path::extension).and_then(|e| e.to_str())
}

/// The first value of the streamed form field `name`, trimmed; 400 when it is over `MAX_FIELD`
/// bytes.
pub(super) fn form_field(fields: &[(String, Vec<u8>)], name: &str) -> Res<Option<String>> {
  form_text(fields, name, MAX_FIELD)
}

/// The first value of the streamed form field `name`, trimmed; 400 when it is over `max` bytes.
pub(super) fn form_text(
  fields: &[(String, Vec<u8>)],
  name: &str,
  max: usize,
) -> Res<Option<String>> {
  let Some((_, value)) = fields.iter().find(|(n, _)| n == name) else { return Ok(None) };
  if value.len() > max {
    return Err(fail(400, format!("the form field {name} is over {max} bytes")));
  }

  Ok(Some(String::from_utf8_lossy(value).trim().to_string()))
}

/// Parses an optional boolean field (`"true"` or `"false"`); empty counts as omitted.
pub(super) fn parse_bool(name: &str, value: Option<&str>) -> Res<Option<bool>> {
  match value {
    None | Some("") => Ok(None),
    Some("true") => Ok(Some(true)),
    Some("false") => Ok(Some(false)),
    Some(v) => Err(fail(400, format!("{name} {v:?} is not true or false"))),
  }
}

/// Parses optional `window_ms` (milliseconds) or `segment` (seconds); `0` selects single-pass.
pub(super) fn parse_window(window_ms: Option<&str>, segment: Option<&str>) -> Res<Option<u32>> {
  if let Some(raw) = window_ms.filter(|s| !s.is_empty()) {
    let ms: u32 = raw
      .parse()
      .map_err(|_| fail(400, format!("window_ms {raw:?} is not a non-negative integer")))?;
    return Ok(Some(ms));
  }
  if let Some(raw) = segment.filter(|s| !s.is_empty()) {
    let secs: u32 = raw
      .parse()
      .map_err(|_| fail(400, format!("segment {raw:?} is not a non-negative integer")))?;
    return Ok(Some(secs.saturating_mul(1000)));
  }
  Ok(None)
}

pub(super) fn query_value(query: &str, key: &str) -> Option<String> {
  http::query(query, key).map(unescape_query)
}

/// Decodes a form-encoded query value: `+` becomes a space, `%XX` becomes a byte.
pub(super) fn unescape_query(raw: &str) -> String {
  let bytes = raw.as_bytes();
  let mut out = Vec::with_capacity(bytes.len());
  let mut i = 0;
  while i < bytes.len() {
    match (bytes[i], bytes.get(i + 1..i + 3)) {
      (b'+', _) => out.push(b' '),
      (b'%', Some(hex)) => match u8::from_str_radix(std::str::from_utf8(hex).unwrap_or(""), 16) {
        Ok(b) => {
          out.push(b);
          i += 2;
        }
        Err(_) => out.push(b'%'),
      },
      (b, _) => out.push(b),
    }
    i += 1;
  }
  String::from_utf8_lossy(&out).into_owned()
}

impl Server {
  pub(super) fn request_defaults(&self) -> RequestDefaults {
    RequestDefaults { vad: self.vad_default, clean: self.clean }
  }

  /// Rejects trailing form fields whose effective options (using the same precedence as the
  /// buffered path) differ from what the started stream already used.
  pub(super) fn check_streamed(
    &self,
    used: &Used,
    model: &ModelInfo,
    speakers: bool,
    takes_language: bool,
    languages: &[String],
    req: &TranscribeRequest,
  ) -> Res<()> {
    let diarize = req.speakers.is_diarized();
    let routed =
      if req.model == used.model_name && req.language == used.language && diarize == used.diarize {
        Some(model)
      } else {
        self.route_request(&req.model, req.language.as_deref(), diarize).info()
      };
    check_streamed_effective(used, model, speakers, takes_language, languages, req, routed)
  }
}
