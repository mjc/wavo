// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Token- and segment-level decode stopping guards and artifact filtering for MOSS windows.

use super::config::MAX_REPEAT_SEGMENTS;
use super::parse;
use crate::qwen3::{STOP, TRIM, repeating, trim};
use crate::whisper::tokenizer::Tokenizer;

/// Why [`DecodeGuard::push`] stopped decoding a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stop {
  Eos,
  Repeat,
  Loop,
  Budget,
}

/// Shared token- and segment-level decode stopping guard for GPU and CPU MOSS loops.
pub(super) struct DecodeGuard<'a> {
  tok: &'a Tokenizer,
  eos: u32,
  budget: usize,
  pending: Vec<u8>,
  parser: parse::StreamParser,
  stop: Option<Stop>,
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
    Self {
      tok,
      eos,
      budget,
      pending: Vec::new(),
      parser: parse::StreamParser::new(opts),
      stop: None,
    }
  }

  /// Appends `next` to `out` and returns `Some(stop)` when decoding should stop.
  pub(super) fn push(&mut self, out: &mut Vec<u32>, next: u32) -> Option<Stop> {
    if next == self.eos {
      return self.record(Stop::Eos);
    }
    out.push(next);
    if let Some(block) = repeating(out, STOP) {
      out.truncate(trim(out, block));
      return self.record(Stop::Repeat);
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
        return self.record(Stop::Loop);
      }
    }
    if out.len() >= self.budget {
      if let Some(block) = repeating(out, TRIM) {
        out.truncate(trim(out, block));
      }
      return self.record(Stop::Budget);
    }
    None
  }

  fn record(&mut self, stop: Stop) -> Option<Stop> {
    self.stop = Some(stop);
    Some(stop)
  }

  /// Whether this guard stopped in a way that should retry at `max_budget`.
  ///
  /// Preserves the original `out.len() >= budget && budget < max_budget && last != eos` rule:
  /// a trimmed-budget stop leaves `out_len < budget` and does not retry, while a segment loop
  /// detected exactly at `budget` leaves `out_len == budget` and does retry.
  pub(super) fn should_retry(&self, out_len: usize, max_budget: usize) -> bool {
    self.budget < max_budget
      && out_len >= self.budget
      && matches!(self.stop, Some(Stop::Budget | Stop::Loop))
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
      if let Some(stop) = guard.push(&mut out, id) {
        stopped_at = Some((id, stop));
        break;
      }
    }
    // 4th `...` segment (id 4) is confirmed when id 5 opens `[`, breaking decode immediately.
    assert_eq!(stopped_at, Some((5, Stop::Loop)));
    assert!(!guard.should_retry(out.len(), 128));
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

  #[test]
  fn decode_guard_reports_eos_and_repeat_without_retry() {
    let vocab = vec!["a", "b"];
    let tok = Tokenizer::from_tokens(&vocab).unwrap();

    // EOS stops without pushing the EOS token and never retries.
    let mut guard = DecodeGuard::new(&tok, 99, 4, Some(30_000));
    let mut out = Vec::new();
    assert_eq!(guard.push(&mut out, 0), None);
    assert_eq!(guard.push(&mut out, 99), Some(Stop::Eos));
    assert_eq!(out, vec![0]);
    assert!(!guard.should_retry(out.len(), 64));

    // Token-level STOP repeat trims to one copy and never retries.
    let mut guard = DecodeGuard::new(&tok, 99, 128, Some(30_000));
    let mut out = Vec::new();
    for _ in 0..63 {
      assert_eq!(guard.push(&mut out, 0), None);
    }
    assert_eq!(guard.push(&mut out, 0), Some(Stop::Repeat));
    assert_eq!(out, vec![0]);
    assert!(!guard.should_retry(out.len(), 256));
  }

  #[test]
  fn decode_guard_budget_boundary_retry_semantics() {
    let block_vocab: Vec<String> = (0..12).map(|i| format!("t{i}")).collect();
    let block_refs: Vec<&str> = block_vocab.iter().map(String::as_str).collect();
    let tok = Tokenizer::from_tokens(&block_refs).unwrap();

    // Untrimmed budget hit retries only when budget < max_budget.
    let mut guard = DecodeGuard::new(&tok, 99, 6, Some(30_000));
    let mut out = Vec::new();
    for id in 0..5u32 {
      assert_eq!(guard.push(&mut out, id), None);
    }
    assert_eq!(guard.push(&mut out, 5), Some(Stop::Budget));
    assert_eq!(out.len(), 6);
    assert!(guard.should_retry(out.len(), 12));
    assert!(!guard.should_retry(out.len(), 6));

    // Trimmed budget stop (3 x 11-token block = 33, below STOP's 64-token bar) does NOT retry.
    let mut guard = DecodeGuard::new(&tok, 99, 33, Some(30_000));
    let mut out = Vec::new();
    let seq: Vec<u32> = (0..11).collect::<Vec<_>>().repeat(3);
    for &id in &seq[..32] {
      assert_eq!(guard.push(&mut out, id), None);
    }
    assert_eq!(guard.push(&mut out, seq[32]), Some(Stop::Budget));
    assert_eq!(out.len(), 11);
    assert!(!guard.should_retry(out.len(), 64));

    // Segment loop detected on the exact budget token leaves out.len() == budget and DOES retry.
    let loop_vocab: Vec<&str> = vec![
      "[0.10][S01]Hello.[1.00]",
      "[1.10][S01]...[1.12]",
      "[1.12][S01]...[1.14]",
      "[1.14][S01]...[1.16]",
      "[1.16][S01]...[1.18]",
      "[1.18][S01]...[1.20]",
    ];
    let loop_tok = Tokenizer::from_tokens(&loop_vocab).unwrap();
    let mut guard = DecodeGuard::new(&loop_tok, 99, 6, Some(30_000));
    let mut out = Vec::new();
    for id in 0..5u32 {
      assert_eq!(guard.push(&mut out, id), None);
    }
    assert_eq!(guard.push(&mut out, 5), Some(Stop::Loop));
    assert_eq!(out.len(), 6);
    assert!(guard.should_retry(out.len(), 64));
    assert!(!guard.should_retry(out.len(), 6));
  }
}
