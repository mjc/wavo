// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Token- and segment-level decode stopping guards and artifact filtering for MOSS windows.

use super::config::MAX_REPEAT_SEGMENTS;
use super::parse;
use crate::qwen3::{STOP, TRIM, repeating, trim};
use crate::whisper::tokenizer::Tokenizer;

/// Shared token- and segment-level decode stopping guard for GPU and CPU MOSS loops.
pub(super) struct DecodeGuard<'a> {
  tok: &'a Tokenizer,
  eos: u32,
  budget: usize,
  pending: Vec<u8>,
  parser: parse::StreamParser,
}

impl<'a> DecodeGuard<'a> {
  pub(super) fn new(
    tok: &'a Tokenizer,
    eos: u32,
    budget: usize,
    max_duration_ms: Option<u32>,
  ) -> Self {
    let opts = parse::ParseOptions {
      max_duration_ms,
      max_repeats: Some(MAX_REPEAT_SEGMENTS),
      ..Default::default()
    };
    Self { tok, eos, budget, pending: Vec::new(), parser: parse::StreamParser::new(opts) }
  }

  /// Appends `next` to `out` and returns `true` when decoding should stop.
  pub(super) fn push(&mut self, out: &mut Vec<u32>, next: u32) -> bool {
    if next == self.eos {
      return true;
    }
    out.push(next);
    if let Some(block) = repeating(out, STOP) {
      out.truncate(trim(out, block));
      return true;
    }
    if (next as usize) < self.tok.len() {
      self.pending.extend_from_slice(self.tok.bytes(next as usize));
      loop {
        match std::str::from_utf8(&self.pending) {
          Ok(s) => {
            self.parser.feed(s);
            self.pending.clear();
            break;
          }
          Err(e) => {
            let valid = e.valid_up_to();
            if valid > 0 {
              let s = std::str::from_utf8(&self.pending[..valid]).unwrap();
              self.parser.feed(s);
              self.pending.drain(..valid);
            }
            if let Some(bad) = e.error_len() {
              self.pending.drain(..bad);
            } else {
              break;
            }
          }
        }
      }
      if self.parser.loop_detected() {
        return true;
      }
    }
    if out.len() >= self.budget {
      if let Some(block) = repeating(out, TRIM) {
        out.truncate(trim(out, block));
      }
      return true;
    }
    false
  }
}

/// Filters unstructured LLM refusal or truncated `[start][Sxx]...` fragments when parsing yields
/// zero valid segments.
pub(super) fn is_unstructured_artifact(raw: &str) -> bool {
  if raw.starts_with('[') {
    return true;
  }
  let lower = raw.to_ascii_lowercase();
  lower.contains("i'm sorry") && lower.contains("assist")
}

/// Parses one window's decoded MOSS output with repetition suppression, trimming trailing
/// pure-ellipsis segments when a repetition loop triggered.
pub(super) fn parse_window_output(raw: &str, max_duration_ms: Option<u32>) -> Vec<parse::Segment> {
  let mut parser = parse::StreamParser::new(parse::ParseOptions {
    max_duration_ms,
    max_repeats: Some(MAX_REPEAT_SEGMENTS),
    ..Default::default()
  });
  let mut segments = parser.feed(raw);
  segments.extend(parser.close());
  if parser.loop_detected() {
    while segments.last().is_some_and(|s| s.events.is_empty() && parse::is_ellipsis_only(&s.text)) {
      segments.pop();
    }
  }
  segments
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn decode_guard_stops_incrementing_timestamp_ellipsis_loop() {
    let vocab: Vec<&str> = vec![
      "[0.10][S01]Hello.[1.00]",
      "[1.10][S01]...[1.12]",
      "[1.12][S01]...[1.14]",
      "[1.14][S01]...[1.16]",
      "[1.16][S01]...[1.18]",
      "[1.18][S01]...[1.20]",
    ];
    let tok = Tokenizer::from_tokens(&vocab).unwrap();
    let mut guard = DecodeGuard::new(&tok, 99, 64, Some(30_000));
    let mut out = Vec::new();
    let mut stopped_at = None;
    for id in 0..vocab.len() as u32 {
      if guard.push(&mut out, id) {
        stopped_at = Some(id);
        break;
      }
    }
    // 4th `...` segment (id 4) is confirmed when id 5 opens `[`, breaking decode immediately.
    assert_eq!(stopped_at, Some(5));
    let raw: String = out.iter().map(|&id| vocab[id as usize]).collect();
    let segs = parse_window_output(&raw, Some(30_000));
    assert_eq!(segs.len(), 1);
    assert_eq!(segs[0].text, "Hello.");

    // Non-ellipsis repeated words keep the first MAX_REPEAT_SEGMENTS and suppress the rest.
    let words = "[0.10][S01]Yes.[0.50][0.60][S01]Yes.[1.00][1.10][S01]Yes.[1.50]\
                 [1.60][S01]Yes.[2.00][2.10][S01]Yes.[2.50]";
    let kept = parse_window_output(words, Some(30_000));
    assert_eq!(kept.len(), MAX_REPEAT_SEGMENTS);
    assert!(kept.iter().all(|s| s.text == "Yes."));
  }
}
