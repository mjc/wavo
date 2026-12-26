// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! `POST /v1/audio/alignments`: forced word alignment for a single <= 60 s mono 16 kHz PCM16 WAV
//! window using the server's lazily loaded `--aligner` GGUF model.
//!
//! Request fields (multipart/form-data, `language` and `words` sent before `file`):
//! - `language`: must be `"en"`
//! - `words`: JSON array of original whitespace-delimited tokens
//! - `file`: mono 16 kHz PCM16 WAV, > 0 samples and <= 60 s
//!
//! Response JSON:
//! `{"model":"<basename>","words":[{"word":"original token","start_ms":0,"end_ms":300},...]}`
//!
//! Original token strings are never written to logs or error messages.

use std::fmt::Write as _;
use std::io::{BufRead, Read, Write};
use std::time::Instant;

use super::{JSON, MAX_FIELD, Reply, Server};
use crate::http::{self, Fail, Head, MultipartLimits, Res, fail};
use crate::output::push_quoted;

/// Maximum multipart request body size for `POST /v1/audio/alignments` (4 MiB).
pub(super) const MAX_ALIGN_BODY: usize = 4 << 20;
/// Maximum uploaded WAV file size (2 MiB: 1,920,000 B for 60 s PCM16 + metadata headroom).
pub(super) const MAX_ALIGN_FILE_BYTES: usize = 2 << 20;
/// Maximum JSON size for the `words` form field (64 KiB).
pub(super) const MAX_ALIGN_WORDS_BYTES: usize = 64 << 10;
/// Maximum number of input tokens accepted in one alignment window.
pub(super) const MAX_ALIGN_TOKENS: usize = 512;
/// Maximum UTF-8 byte length of any single token in `words`.
pub(super) const MAX_ALIGN_TOKEN_BYTES: usize = 256;
/// Maximum decoded audio length in samples (60 s at 16 kHz).
pub(super) const MAX_ALIGN_SAMPLES: usize = 60 * 16_000;
const ALIGN_RATE: u32 = 16_000;

/// Parsed and validated pre-file form fields for `POST /v1/audio/alignments`.
#[derive(Debug, PartialEq, Eq)]
struct AlignForm {
  language: String,
  originals: Vec<String>,
  units: Vec<String>,
}

/// Validated aligned word entry returned in JSON response order.
#[derive(Debug, PartialEq, Eq)]
struct AlignedWord {
  word: String,
  start_ms: u32,
  end_ms: u32,
}

fn find_unique_utf8<'a>(fields: &'a [(String, Vec<u8>)], name: &str, max: usize) -> Res<&'a str> {
  let mut iter = fields.iter().filter(|(k, _)| k == name);
  let Some((_, raw)) = iter.next() else {
    return Err(fail(400, format!("send {name} before file")));
  };
  if iter.next().is_some() {
    return Err(fail(400, format!("duplicate form field {name}")));
  }
  if raw.len() > max {
    return Err(fail(400, format!("the form field {name} is over {max} bytes")));
  }
  std::str::from_utf8(raw).map_err(|_| fail(400, format!("{name} must be valid UTF-8")))
}

/// Parses and validates `language` and `words` from fields arriving before `file`.
fn parse_align_pre_file(seen: &[(String, Vec<u8>)]) -> Res<AlignForm> {
  let language = find_unique_utf8(seen, "language", MAX_FIELD)?.trim();
  if language != "en" {
    return Err(fail(400, "language must be \"en\""));
  }
  let words_raw = find_unique_utf8(seen, "words", MAX_ALIGN_WORDS_BYTES)?;
  let (originals, units) = parse_align_words(words_raw)?;
  Ok(AlignForm { language: language.to_string(), originals, units })
}

/// Parses a JSON array of original whitespace-delimited tokens and builds one normalized aligner
/// unit per input token. Never echoes token text in errors.
fn parse_align_words(raw: &str) -> Res<(Vec<String>, Vec<String>)> {
  let value: serde_json::Value = serde_json::from_str(raw)
    .map_err(|_| fail(400, "words must be a valid JSON array of strings"))?;
  let arr = value.as_array().ok_or_else(|| fail(400, "words must be a JSON array of strings"))?;
  if arr.len() > MAX_ALIGN_TOKENS {
    return Err(fail(400, format!("words exceeds maximum of {MAX_ALIGN_TOKENS} tokens")));
  }
  let mut originals = Vec::with_capacity(arr.len());
  let mut units = Vec::with_capacity(arr.len());
  for (i, item) in arr.iter().enumerate() {
    let token = item.as_str().ok_or_else(|| fail(400, format!("words[{i}] must be a string")))?;
    if token.is_empty() {
      return Err(fail(400, format!("words[{i}] must not be empty")));
    }
    if token.len() > MAX_ALIGN_TOKEN_BYTES {
      return Err(fail(400, format!("words[{i}] exceeds {MAX_ALIGN_TOKEN_BYTES} bytes")));
    }
    if token.chars().any(char::is_whitespace) {
      return Err(fail(400, format!("words[{i}] must not contain whitespace")));
    }
    let unit = wavo::_normalize_align_token(token);
    if unit.is_empty() {
      return Err(fail(400, format!("words[{i}] has no alignable characters")));
    }
    originals.push(token.to_string());
    units.push(unit);
  }
  Ok((originals, units))
}

fn read_bounded_file(r: &mut impl Read, limit: usize) -> Res<Vec<u8>> {
  let mut out = Vec::new();
  let mut buf = [0u8; 8192];
  loop {
    let n = r.read(&mut buf).map_err(|e| fail(400, format!("reading the audio: {e}")))?;
    if n == 0 {
      return Ok(out);
    }
    if out.len().saturating_add(n) > limit {
      return Err(fail(413, format!("file exceeds maximum size of {} MB", limit >> 20)));
    }
    out.extend_from_slice(&buf[..n]);
  }
}

/// Strictly parses a mono 16 kHz PCM16 RIFF/WAVE payload of 1 to [`MAX_ALIGN_SAMPLES`] samples.
fn parse_pcm16_wav_16k_mono(bytes: &[u8]) -> Res<Vec<f32>> {
  if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
    return Err(fail(400, "file must be a mono 16 kHz PCM16 WAV"));
  }
  let mut pos = 12usize;
  let mut saw_fmt = false;
  while pos < bytes.len() {
    if bytes.len() - pos < 8 {
      return Err(fail(400, "file has a truncated WAV chunk header"));
    }
    let id = &bytes[pos..pos + 4];
    let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().expect("4 bytes"));
    pos += 8;
    if id == b"fmt " {
      if saw_fmt {
        return Err(fail(400, "file has duplicate WAV fmt chunks"));
      }
      let len =
        usize::try_from(size).map_err(|_| fail(400, "file has an invalid WAV fmt chunk"))?;
      let end = pos
        .checked_add(len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| fail(400, "file has a truncated WAV fmt chunk"))?;
      if len < 16 {
        return Err(fail(400, "file has a truncated WAV fmt chunk"));
      }
      let fmt = &bytes[pos..pos + 16];
      let format = u16::from_le_bytes([fmt[0], fmt[1]]);
      let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
      let sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
      let block_align = u16::from_le_bytes([fmt[12], fmt[13]]);
      let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
      if format != 1 || channels != 1 || sample_rate != ALIGN_RATE || bits != 16 || block_align != 2
      {
        return Err(fail(400, "file must be a mono 16 kHz PCM16 WAV"));
      }
      saw_fmt = true;
      pos = end.saturating_add(len & 1);
    } else if id == b"data" {
      if !saw_fmt {
        return Err(fail(400, "file has WAV data before fmt chunk"));
      }
      let data = if size == u32::MAX {
        &bytes[pos..]
      } else {
        let len =
          usize::try_from(size).map_err(|_| fail(400, "file has an invalid WAV data chunk"))?;
        let end = pos
          .checked_add(len)
          .filter(|&e| e <= bytes.len())
          .ok_or_else(|| fail(400, "file has a truncated WAV data chunk"))?;
        &bytes[pos..end]
      };
      if !data.len().is_multiple_of(2) {
        return Err(fail(400, "file has an incomplete PCM16 sample"));
      }
      let sample_count = data.len() / 2;
      if sample_count == 0 {
        return Err(fail(400, "file contains no audio samples"));
      }
      if sample_count > MAX_ALIGN_SAMPLES {
        return Err(fail(400, "file exceeds maximum duration of 60 seconds"));
      }
      let pcm =
        data.as_chunks::<2>().0.iter().map(|&s| i16::from_le_bytes(s) as f32 / 32768.0).collect();
      return Ok(pcm);
    } else {
      let len = usize::try_from(size).map_err(|_| fail(400, "file has an invalid WAV chunk"))?;
      let end = pos
        .checked_add(len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| fail(400, "file has a truncated WAV chunk"))?;
      pos = end.saturating_add(len & 1);
    }
  }
  Err(fail(400, "file must be a mono 16 kHz PCM16 WAV"))
}

/// Maps aligner errors without forwarding any text or internal paths.
fn map_align_error(err: wavo::Error) -> Fail {
  let msg = err.to_string();
  if msg.contains("exceeds bounded limit") {
    fail(400, "alignment input exceeds bounded window or token limits")
  } else if msg.contains("audio too short") {
    fail(400, "file is too short for alignment")
  } else if msg.contains("not supported by this aligner") {
    fail(400, "language is not supported by the configured aligner")
  } else if msg.contains("encoded to zero tokens") {
    fail(400, "alignment token could not be encoded")
  } else {
    fail(500, "forced alignment failed")
  }
}

/// Validates and clamps returned clip-relative timestamps, pairing them with the original tokens
/// in request order. An empty `aligned` slice represents silence and yields an empty list.
fn build_alignment_words(
  originals: &[String],
  aligned: &[(u32, u32)],
  clip_ms: u32,
) -> Res<Vec<AlignedWord>> {
  if originals.is_empty() || aligned.is_empty() {
    return Ok(Vec::new());
  }
  if aligned.len() != originals.len() {
    return Err(fail(500, "alignment returned an unexpected timestamp count"));
  }
  if aligned.iter().any(|&(s, e)| s > e) {
    return Err(fail(500, "alignment produced invalid timestamps"));
  }
  if aligned.windows(2).any(|w| w[0].1 > w[1].0) {
    return Err(fail(500, "alignment produced non-monotonic timestamps"));
  }
  if aligned.iter().all(|&(s, _)| s > clip_ms) {
    return Err(fail(500, "alignment produced out-of-range timestamps"));
  }
  let words = originals
    .iter()
    .zip(aligned)
    .map(|(word, &(s, e))| {
      // Clamp minor 80 ms frame-quantization overhang at the clip end while preserving order.
      let start_ms = s.min(clip_ms);
      let end_ms = e.min(clip_ms).max(start_ms);
      AlignedWord { word: word.clone(), start_ms, end_ms }
    })
    .collect();
  Ok(words)
}

fn alignment_json(model: &str, words: &[AlignedWord]) -> String {
  let mut out = String::with_capacity(64 + words.len().saturating_mul(40));
  out.push_str("{\"model\":");
  push_quoted(&mut out, model);
  out.push_str(",\"words\":[");
  for (i, w) in words.iter().enumerate() {
    if i > 0 {
      out.push(',');
    }
    out.push_str("{\"word\":");
    push_quoted(&mut out, &w.word);
    write!(out, ",\"start_ms\":{},\"end_ms\":{}}}", w.start_ms, w.end_ms).unwrap();
  }
  out.push_str("]}\n");
  out
}

/// Core request handler parameterized by the aligner callback for unit testing.
fn handle_align_request(
  head: &Head,
  r: &mut (impl BufRead + Send + Sync),
  w: &mut impl Write,
  model_name: &str,
  run: impl FnOnce(Vec<f32>, Vec<String>, String) -> Res<Vec<(u32, u32)>>,
) -> Res<Reply> {
  let mut fields = Vec::new();
  let mut form: Option<AlignForm> = None;
  let limits = MultipartLimits {
    body: Some(MAX_ALIGN_BODY as u64),
    pre_file: None,
    file_field: "file",
    fields: &[("language", MAX_FIELD), ("words", MAX_ALIGN_WORDS_BYTES)],
  };
  let wav_bytes =
    http::multipart_stream_with_limits(r, w, head, limits, &mut fields, |_, reader, seen| {
      form = Some(parse_align_pre_file(seen)?);
      read_bounded_file(reader, MAX_ALIGN_FILE_BYTES)
    })?;
  let Some(wav_bytes) = wav_bytes else {
    return Err(fail(400, "send the audio in the form field file"));
  };
  let form = form.ok_or_else(|| fail(400, "send language and words before file"))?;
  if fields.iter().filter(|(k, _)| k == "language").count() != 1 {
    return Err(fail(400, "duplicate form field language"));
  }
  if fields.iter().filter(|(k, _)| k == "words").count() != 1 {
    return Err(fail(400, "duplicate form field words"));
  }

  let pcm = parse_pcm16_wav_16k_mono(&wav_bytes)?;
  drop(wav_bytes);
  let clip_ms = ((pcm.len() as u64) * 1000 / u64::from(ALIGN_RATE)).min(u32::MAX as u64) as u32;
  let requested = form.originals.len();
  if requested == 0 {
    let body = alignment_json(model_name, &[]);
    let note = format!("{model_name}: 0/0 words, {clip_ms} ms");
    return Ok(Reply { content_type: JSON, body, note });
  }

  let t = Instant::now();
  let aligned = run(pcm, form.units, form.language)?;
  let words = build_alignment_words(&form.originals, &aligned, clip_ms)?;
  let returned = words.len();
  let body = alignment_json(model_name, &words);
  let note = format!(
    "{model_name}: {returned}/{requested} words, {clip_ms} ms, {} ms",
    t.elapsed().as_millis()
  );
  Ok(Reply { content_type: JSON, body, note })
}

impl Server {
  /// `POST /v1/audio/alignments`: aligns caller-supplied English whitespace-delimited tokens
  /// against a single <= 60 s mono 16 kHz PCM16 WAV window using `--aligner`.
  pub(super) fn align(
    &self,
    head: &Head,
    r: &mut (impl BufRead + Send + Sync),
    w: &mut impl Write,
  ) -> Res<Reply> {
    self.ensure_aligner_configured()?;
    let _upload = self.acquire_upload()?;
    let model_name = self.aligner.name.clone();
    handle_align_request(head, r, w, &model_name, |pcm, units, language| {
      let samples = pcm.len();
      let aligner = self.aligner()?;
      self.batch.run_exclusive_value(samples, move || {
        aligner.align_units(&pcm, &units, &language).map_err(map_align_error)
      })
    })
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn make_wav(
    channels: u16,
    sample_rate: u32,
    bits: u16,
    format: u16,
    pcm_bytes: &[u8],
  ) -> Vec<u8> {
    let block_align = channels * (bits / 8);
    let byte_rate = sample_rate * u32::from(block_align);
    let mut out = Vec::with_capacity(44 + pcm_bytes.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32 + pcm_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&format.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(pcm_bytes);
    out
  }

  fn multipart_request(parts: &[(&str, Option<&str>, &[u8])]) -> (Head, Vec<u8>) {
    let boundary = "align-boundary-123";
    let mut body = Vec::new();
    for (name, filename, data) in parts {
      body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
      match filename {
        Some(f) => body.extend_from_slice(
          format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"{f}\"\r\n\r\n")
            .as_bytes(),
        ),
        None => body.extend_from_slice(
          format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        ),
      }
      body.extend_from_slice(data);
      body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    let head = Head {
      method: "POST".into(),
      path: "/v1/audio/alignments".into(),
      query: String::new(),
      headers: vec![
        ("content-type".into(), format!("multipart/form-data; boundary={boundary}")),
        ("content-length".into(), body.len().to_string()),
      ],
    };
    (head, body)
  }

  #[test]
  fn parses_strict_mono_16k_pcm16_wav_and_rejects_invalid_formats() {
    let pcm_bytes: Vec<u8> = (0i16..1600).flat_map(|i| i.to_le_bytes()).collect();
    let ok = make_wav(1, 16_000, 16, 1, &pcm_bytes);
    let parsed = parse_pcm16_wav_16k_mono(&ok).unwrap();
    assert_eq!(parsed.len(), 1600);
    assert_eq!(parsed[0], 0.0);
    assert!((parsed[1] - 1.0 / 32768.0).abs() < 1e-7);

    // Non-standard intermediate odd-sized chunk is skipped properly.
    let mut with_junk = b"RIFF\0\0\0\0WAVEJUNK".to_vec();
    with_junk.extend_from_slice(&3u32.to_le_bytes());
    with_junk.extend_from_slice(b"abc\0");
    with_junk.extend_from_slice(&ok[12..]);
    assert_eq!(parse_pcm16_wav_16k_mono(&with_junk).unwrap().len(), 1600);

    // Wrong channels, rate, bit depth, format tag, empty, odd data, truncated, and non-WAV.
    assert_eq!(
      parse_pcm16_wav_16k_mono(&make_wav(2, 16_000, 16, 1, &pcm_bytes)).unwrap_err().status,
      400
    );
    assert_eq!(
      parse_pcm16_wav_16k_mono(&make_wav(1, 8_000, 16, 1, &pcm_bytes)).unwrap_err().status,
      400
    );
    assert_eq!(
      parse_pcm16_wav_16k_mono(&make_wav(1, 16_000, 24, 1, &pcm_bytes)).unwrap_err().status,
      400
    );
    assert_eq!(
      parse_pcm16_wav_16k_mono(&make_wav(1, 16_000, 16, 3, &pcm_bytes)).unwrap_err().status,
      400
    );
    assert_eq!(parse_pcm16_wav_16k_mono(&make_wav(1, 16_000, 16, 1, &[])).unwrap_err().status, 400);
    assert_eq!(
      parse_pcm16_wav_16k_mono(&make_wav(1, 16_000, 16, 1, &[0, 0, 0])).unwrap_err().status,
      400
    );
    assert_eq!(parse_pcm16_wav_16k_mono(&ok[..ok.len() - 4]).unwrap_err().status, 400);
    assert_eq!(parse_pcm16_wav_16k_mono(b"ID3notawavfile").unwrap_err().status, 400);

    // Strictly enforces <= 60 s window.
    let over_60s = vec![0u8; (MAX_ALIGN_SAMPLES + 1) * 2];
    let err = parse_pcm16_wav_16k_mono(&make_wav(1, 16_000, 16, 1, &over_60s)).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("60 seconds"), "{}", err.message);
  }

  #[test]
  fn validates_words_preserves_originals_and_never_leaks_text_in_errors() {
    let (orig, units) =
      parse_align_words(r#"["Hello,","50-minute","don't","world!","\"quoted\""]"#).unwrap();
    assert_eq!(orig, ["Hello,", "50-minute", "don't", "world!", "\"quoted\""]);
    assert_eq!(units, ["Hello", "50minute", "don't", "world", "quoted"]);

    let secret = "SECRETTOKEN";
    for bad in [
      format!("[\"{secret} extra\"]"),
      "[\"\"]".to_string(),
      "[\"...\"]".to_string(),
      format!("{{\"bad\":\"{secret}\"}}"),
      format!("[\"{secret}"),
      format!("[\"{}\"]", "a".repeat(MAX_ALIGN_TOKEN_BYTES + 1)),
    ] {
      let err = parse_align_words(&bad).unwrap_err();
      assert_eq!(err.status, 400, "{bad}");
      assert!(!err.message.contains(secret), "leaked token text: {}", err.message);
    }

    let too_many = format!("[{}]", vec!["\"a\""; MAX_ALIGN_TOKENS + 1].join(","));
    let err = parse_align_words(&too_many).unwrap_err();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("512"), "{}", err.message);
  }

  #[test]
  fn handles_alignment_request_order_silence_and_timestamp_checks() {
    let wav = make_wav(1, 16_000, 16, 1, &vec![0u8; 16_000 * 2]);
    let (head, body) = multipart_request(&[
      ("language", None, b"en"),
      ("words", None, br#"["Hello,","don't","end!"]"#),
      ("file", Some("clip.wav"), &wav),
    ]);
    let mut r = &body[..];
    let mut w = Vec::new();
    let reply =
      handle_align_request(&head, &mut r, &mut w, "qwen3-aligner.gguf", |pcm, units, lang| {
        assert_eq!(pcm.len(), 16_000);
        assert_eq!(lang, "en");
        assert_eq!(units, ["Hello", "don't", "end"]);
        // Final end_ms slightly overhangs 1000 ms due to 80 ms quantization and clamps cleanly.
        Ok(vec![(0, 320), (320, 640), (720, 1040)])
      })
      .unwrap();
    assert_eq!(reply.content_type, JSON);
    assert_eq!(
      reply.body,
      "{\"model\":\"qwen3-aligner.gguf\",\"words\":[{\"word\":\"Hello,\",\"start_ms\":0,\"end_ms\":320},{\"word\":\"don't\",\"start_ms\":320,\"end_ms\":640},{\"word\":\"end!\",\"start_ms\":720,\"end_ms\":1000}]}\n"
    );
    assert!(!reply.note.contains("Hello") && !reply.note.contains("don't"), "{}", reply.note);

    // Silence returns empty words list.
    let mut r = &body[..];
    let mut w = Vec::new();
    let silent =
      handle_align_request(&head, &mut r, &mut w, "qwen3-aligner.gguf", |_, _, _| Ok(Vec::new()))
        .unwrap();
    assert_eq!(silent.body, "{\"model\":\"qwen3-aligner.gguf\",\"words\":[]}\n");

    // Empty words array succeeds without invoking the aligner.
    let (empty_head, empty_body) = multipart_request(&[
      ("language", None, b"en"),
      ("words", None, b"[]"),
      ("file", Some("clip.wav"), &wav),
    ]);
    let mut r = &empty_body[..];
    let mut w = Vec::new();
    let empty = handle_align_request(&empty_head, &mut r, &mut w, "m.gguf", |_, _, _| {
      panic!("aligner should not run for empty words")
    })
    .unwrap();
    assert_eq!(empty.body, "{\"model\":\"m.gguf\",\"words\":[]}\n");

    // Fields arriving after file are rejected with 400 before running aligner.
    let (late_head, late_body) = multipart_request(&[
      ("language", None, b"en"),
      ("file", Some("clip.wav"), &wav),
      ("words", None, br#"["hello"]"#),
    ]);
    let mut r = &late_body[..];
    let mut w = Vec::new();
    let err = handle_align_request(&late_head, &mut r, &mut w, "m.gguf", |_, _, _| {
      panic!("aligner should not run")
    })
    .err()
    .unwrap();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("before file"), "{}", err.message);

    // Duplicate words after file is rejected.
    let (dup_head, dup_body) = multipart_request(&[
      ("language", None, b"en"),
      ("words", None, br#"["hello"]"#),
      ("file", Some("clip.wav"), &wav),
      ("words", None, br#"["world"]"#),
    ]);
    let mut r = &dup_body[..];
    let mut w = Vec::new();
    let err = handle_align_request(&dup_head, &mut r, &mut w, "m.gguf", |_, _, _| {
      panic!("aligner should not run")
    })
    .err()
    .unwrap();
    assert_eq!(err.status, 400);
    assert!(err.message.contains("duplicate"), "{}", err.message);

    // Non-en language is rejected.
    let (lang_head, lang_body) = multipart_request(&[
      ("language", None, b"ru"),
      ("words", None, br#"["hello"]"#),
      ("file", Some("clip.wav"), &wav),
    ]);
    let mut r = &lang_body[..];
    let mut w = Vec::new();
    let err = handle_align_request(&lang_head, &mut r, &mut w, "m.gguf", |_, _, _| {
      panic!("aligner should not run")
    })
    .err()
    .unwrap();
    assert_eq!(err.status, 400);

    // Safe timestamp checks reject count mismatch, inverted, non-monotonic, and runaway spans.
    let orig = vec!["a".to_string(), "b".to_string()];
    assert_eq!(build_alignment_words(&orig, &[(0, 80)], 1000).unwrap_err().status, 500);
    assert_eq!(
      build_alignment_words(&orig, &[(200, 100), (200, 300)], 1000).unwrap_err().status,
      500
    );
    assert_eq!(
      build_alignment_words(&orig, &[(0, 300), (200, 400)], 1000).unwrap_err().status,
      500
    );
    assert_eq!(
      build_alignment_words(&orig, &[(2000, 2080), (2080, 2160)], 1000).unwrap_err().status,
      500
    );
  }
}
