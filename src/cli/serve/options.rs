// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
use std::path::Path;
use std::time::Duration;

use wavo::hub::ModelInfo;

use super::route::{check_language, same_model};
use super::slots::Loaded;
use super::{HOTWORDS_FIELD, MAX_FIELD, MAX_HOTWORDS, Server, Used};
use crate::audio;
use crate::http::{self, Head, Res, fail};

/// True when the fields seen before `file` require buffering the full PCM before transcribing.
pub(super) fn upload_needs_full_audio(
  seen: &[(String, Vec<u8>)],
  vad_default: bool,
  _cluster_default: bool,
) -> Res<bool> {
  let field = |name| form_field(seen, name);
  let segment_ms = parse_window(field("window_ms")?.as_deref(), field("segment")?.as_deref())?;
  if matches!(segment_ms, Some(0 | u32::MAX)) {
    return Ok(true);
  }
  if parse_bool("vad", field("vad")?.as_deref())?.unwrap_or(vad_default) {
    return Ok(true);
  }
  if parse_channel(field("channel")?.as_deref())? != audio::ChannelMode::Mix {
    return Ok(true);
  }
  // Models with native speakers (MOSS) capture a bounded clean-span reservoir while streaming;
  // `stream_start` still falls back to buffering for models without native speakers.
  Ok(false)
}

/// A duration such as `30s`, `10m` or `1h`; a plain number is seconds.
pub(super) fn duration(s: &str) -> Option<Duration> {
  let mut units = [("s", 1), ("m", 60), ("h", 3600)].into_iter();
  let (n, secs) = units.find_map(|(u, secs)| Some((s.strip_suffix(u)?, secs))).unwrap_or((s, 1));
  n.parse::<u64>().ok()?.checked_mul(secs).map(Duration::from_secs)
}

/// what a started stream already used, returning 400 when any effective choice changed.
/// Compares the effective options parsed from all form fields (pre- and post-`file`) against
#[allow(clippy::too_many_arguments)]
pub(super) fn check_streamed_effective(
  used: &Used,
  model: &ModelInfo,
  speakers: bool,
  takes_language: bool,
  languages: &[String],
  use_vad: bool,
  segment_ms: Option<u32>,
  clean: bool,
  language: Option<&str>,
  hotwords: Option<&str>,
  routed: Option<&ModelInfo>,
  model_name: &str,
  diarize: bool,
) -> Res<()> {
  let change = |what: &str| {
    fail(
      400,
      format!(
        "{what} came after the audio: send form fields before file, or use POST /asr query params"
      ),
    )
  };
  if use_vad {
    return Err(change("vad=true"));
  }
  if segment_ms != used.segment_ms {
    return Err(change("window_ms/segment"));
  }
  if clean != used.clean {
    return Err(change("clean"));
  }
  if let Some(routed) = routed {
    if routed != model {
      return Err(change("model"));
    }
  } else if !model_name.is_empty() && !same_model(model, model_name) {
    return Err(change("model"));
  }
  if language != used.language.as_deref() {
    if takes_language {
      return Err(change("language"));
    }
    check_language(model.name, languages, language)?;
  }
  if hotwords != used.hotwords.as_deref() {
    return Err(change("hotwords"));
  }
  if diarize && !speakers {
    return Err(change("diarize"));
  }
  Ok(())
}

/// Clones `options` for rolling streaming inference, clearing `language` when the model detects
/// language itself (matching `transcribe_pcm`, while leaving `options.language` for the reply).
pub(super) fn stream_options(
  model: &Loaded,
  options: &wavo::Options,
  segment_ms: Option<u32>,
) -> wavo::Options {
  let mut o = options.clone();
  o.window_ms = segment_ms;
  if o.language.is_some() && !model.model.takes_language() {
    o.language = None;
  }
  o
}

/// Parses the optional `channel` query parameter (`mix`, `center`, or `auto-center`).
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
  /// Rejects trailing form fields whose effective options (using the same precedence as the
  /// buffered path) differ from what the started stream already used.
  #[allow(clippy::too_many_arguments)]
  pub(super) fn check_streamed(
    &self,
    used: &Used,
    model: &ModelInfo,
    speakers: bool,
    takes_language: bool,
    languages: &[String],
    fields: &[(String, Vec<u8>)],
    diarize: bool,
  ) -> Res<()> {
    let field = |name| form_field(fields, name);
    let segment_ms = parse_window(field("window_ms")?.as_deref(), field("segment")?.as_deref())?;
    let use_vad = parse_bool("vad", field("vad")?.as_deref())?.unwrap_or(self.vad_default);
    let clean = parse_bool("clean", field("clean")?.as_deref())?.unwrap_or(self.clean);
    let language = field("language")?.filter(|l| !l.is_empty());
    let hotwords = form_text(fields, HOTWORDS_FIELD, MAX_HOTWORDS)?;
    let name = field("model")?.unwrap_or_default();
    let routed = if name == used.model_name && language == used.language && diarize == used.diarize
    {
      Some(model)
    } else {
      self.choose_model_info(&name, language.as_deref(), diarize)
    };
    check_streamed_effective(
      used,
      model,
      speakers,
      takes_language,
      languages,
      use_vad,
      segment_ms,
      clean,
      language.as_deref(),
      hotwords.as_deref(),
      routed,
      &name,
      diarize,
    )
  }
}
