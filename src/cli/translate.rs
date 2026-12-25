// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! CLI subtitle translation helpers and pure-Rust corpus chrF evaluator.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use wavo::{Transcript, TranslateOptions, Translator, Utterance};

use crate::lid;
use crate::review_tags::{ErrorTag, tag_translation};
use crate::subtitles::{self, Cue};

const MAX_HISTORY: usize = 4;
const MAX_CONTEXT_CHARS: usize = 600;
const SCENE_GAP_MS: u32 = 10_000;
const CHRF_MAX_ORDER: usize = 6;
const CHRF_BETA: f64 = 2.0;

/// Result of translating a transcript per utterance or cue while preserving timings.
pub struct Translated {
  pub text: String,
  pub utterances: Vec<Utterance>,
  pub cues: Vec<Cue>,
}

/// Parses glossary entries from `SRC=DST`, `SRC->DST`, or `SRC→DST` pairs (comma-separated, or
/// `@FILE` with one entry per line).
pub fn parse_glossary(raw: &str, out: &mut Vec<(String, String)>) -> Result<()> {
  let content = match raw.strip_prefix('@') {
    Some(path) => std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?,
    None => raw.replace(',', "\n"),
  };
  for line in content.trim_start_matches('\u{feff}').lines() {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
      continue;
    }
    let pair =
      line.split_once('→').or_else(|| line.split_once("->")).or_else(|| line.split_once('='));
    let Some((src, dst)) = pair else {
      bail!("glossary entry {line:?} must use SRC=DST, SRC->DST, or SRC→DST");
    };
    let (src, dst) = (src.trim(), dst.trim());
    ensure!(!src.is_empty() && !dst.is_empty(), "glossary entry {line:?} has an empty term");
    if let Some(existing) = out.iter_mut().find(|(k, _)| k == src) {
      existing.1 = dst.to_string();
    } else {
      out.push((src.to_string(), dst.to_string()));
    }
  }
  Ok(())
}

/// The primary subtag of `code`, lowercase (`en-US` -> `en`).
fn normalize_code(code: &str) -> Cow<'_, str> {
  let base = code.split(['-', '_']).next().unwrap_or(code);
  if base.bytes().any(|b| b.is_ascii_uppercase()) {
    Cow::Owned(base.to_ascii_lowercase())
  } else {
    Cow::Borrowed(base)
  }
}

/// The script `code` is normally written in, as `lid::script_hint` names scripts.
fn target_script(code: &str) -> &'static str {
  match code {
    "ja" => "ja",
    "zh" | "yue" => "zh",
    "ko" => "ko",
    "he" => "he",
    "th" => "th",
    "hi" => "hi",
    "ru" | "uk" | "be" | "bg" | "mk" | "sr" => "cyr",
    "ar" | "fa" | "ur" => "ar",
    _ => "lat",
  }
}

/// Whether `cleaned` text (after `lid::strip_markup_and_events`) is written in a script
/// `target_norm` is not, so short or ambiguous text still needs translating. Han-only text counts
/// as Japanese when the target is Japanese.
fn script_mismatch(cleaned: &str, target_norm: &str) -> bool {
  let target = target_script(target_norm);
  match lid::script_hint(cleaned) {
    Some("zh") => target != "zh" && target != "ja",
    Some(script) => script != target,
    None => cleaned.chars().any(char::is_alphabetic) && target != "lat",
  }
}

/// The source to translate `text` with, or `None` to keep it: the detected language when it differs
/// from `target`, else nothing for text of `target`'s script, else the hinted source.
#[cfg(test)]
fn decide_source(
  text: &str,
  target: &str,
  prev_speaker_lang: Option<&str>,
  source_hint: Option<&str>,
) -> Option<Option<String>> {
  let res = lid::classify_utterance(text, prev_speaker_lang);
  let target_norm = normalize_code(target);
  let hint = source_hint.map(normalize_code).filter(|s| s.as_ref() != target_norm.as_ref());
  decide_from_lid(&res, text, target_norm.as_ref(), hint.as_deref()).map(|s| s.map(str::to_string))
}

/// `decide_source` for an already classified utterance: `None` keeps the text untouched,
/// `Some(None)` translates without a source hint, and `Some(Some(src))` translates from `src`.
fn decide_from_lid<'a>(
  res: &lid::LidResult,
  text: &str,
  target_norm: &str,
  hint: Option<&'a str>,
) -> Option<Option<&'a str>> {
  if let Some(code) = res.code {
    return (code != target_norm).then_some(Some(code));
  }
  if res.evidence == "no-letters" {
    return None;
  }
  let cleaned = lid::strip_markup_and_events(text);
  if !script_mismatch(&cleaned, target_norm) {
    // When `classify_utterance` abstained below 0.5 confidence in the target's script:
    // - An explicit differing `--from` hint (`en -> es`) translates it directly.
    // - Without a hint targeting English, keep the line untouched so low-confidence whatlang noise
    //   (e.g. `cym` at 0.002 or `nob` at 0.05 on short colloquial English) never rewrites real
    //   English dialogue. Other Latin targets still fall back to `lid::should_translate`.
    if res.evidence == "latin-ambiguous" {
      if hint.is_some() {
        return Some(hint);
      }
      if target_norm != "en"
        && let Some(src) = lid::should_translate(&cleaned, target_norm)
      {
        return Some(Some(src));
      }
    }
    return None;
  }
  Some(hint)
}

/// The last confidently classified language of a speaker, never one guessed from the speaker alone.
fn confident_lang(res: &lid::LidResult) -> Option<&'static str> {
  res.code.filter(|_| !res.unknown && res.evidence != "speaker-context")
}

/// Escapes prompt-injection markers in a context line: full-width brackets around instructions and
/// forged chat-template or reasoning delimiters.
///
/// Full-width template brackets become ASCII (`【` -> `[`, `】` -> `]`), and a template-like angle
/// tag (`<|im_end|>`, `</think>`, `<think`, `<reasoning>`) gets a space after its `<`, so it can
/// neither open nor close a chat-template slot. Ordinary text, including math such as `a < b`, is
/// unchanged.
#[cfg(test)]
fn escape_delimiters(text: &str) -> String {
  let mut out = String::with_capacity(text.len());
  escape_delimiters_into(text, &mut out);
  out
}

fn escape_delimiters_into(text: &str, out: &mut String) {
  for (i, c) in text.char_indices() {
    match c {
      '【' => out.push('['),
      '】' => out.push(']'),
      '<' => {
        out.push('<');
        if is_template_tag(&text[i + 1..]) {
          out.push(' ');
        }
      }
      _ => out.push(c),
    }
  }
}

/// Chat-template tag names that must not survive verbatim inside context text.
const TEMPLATE_TAGS: &[&str] = &[
  "analysis",
  "assistant",
  "channel",
  "function",
  "im_end",
  "im_sep",
  "im_start",
  "message",
  "reasoning",
  "scratchpad",
  "system",
  "think",
  "thinking",
  "tool",
  "tool_call",
  "user",
];

/// Whether the text right after a `<` opens a template-like tag.
fn is_template_tag(rest: &str) -> bool {
  let Some(first) = rest.chars().next() else {
    return false;
  };
  if matches!(first, '|' | '/' | '!') {
    return true;
  }
  if !first.is_ascii_alphabetic() {
    return false;
  }
  let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(rest.len());
  let tag = &rest[..end];
  TEMPLATE_TAGS.iter().any(|t| tag.eq_ignore_ascii_case(t))
}

/// Marks non-overlapping, case-insensitive, word-boundary occurrences of `term` in `chars`.
fn claim_term_spans(
  chars: &[char],
  term: &[char],
  claimed: &mut [bool],
  mut on_hit: impl FnMut(usize),
) {
  let width = term.len();
  if width == 0 || width > chars.len() {
    return;
  }
  let mut pos = 0;
  while pos + width <= chars.len() {
    let end = pos + width;
    let free = !claimed[pos..end].iter().any(|&c| c);
    let left = pos == 0 || !is_word(chars[pos - 1]);
    let right = end == chars.len() || !is_word(chars[end]);
    if free && left && right && chars[pos..end].iter().zip(term).all(|(&a, &b)| chars_equal(a, b)) {
      claimed[pos..end].fill(true);
      on_hit(pos);
      pos = end;
    } else {
      pos += 1;
    }
  }
}

/// Pre-indexed glossary terms and reusable scratch buffers for per-cue matching.
struct GlossaryIndex {
  /// `(glossary_index, range in term_chars)` for non-empty source terms, sorted longest first
  /// then by glossary index.
  terms: Vec<(usize, Range<usize>)>,
  term_chars: Vec<char>,
  chars: Vec<char>,
  claimed: Vec<bool>,
  hits: Vec<(usize, usize)>,
}

impl GlossaryIndex {
  fn new(glossary: &[(String, String)]) -> Self {
    let mut terms = Vec::new();
    let mut term_chars = Vec::new();
    for (gi, (src, _)) in glossary.iter().enumerate() {
      if src.trim().is_empty() {
        continue;
      }
      let start = term_chars.len();
      term_chars.extend(src.chars());
      terms.push((gi, start..term_chars.len()));
    }
    terms.sort_by(|&(ai, ref ar), &(bi, ref br)| br.len().cmp(&ar.len()).then_with(|| ai.cmp(&bi)));
    Self { terms, term_chars, chars: Vec::new(), claimed: Vec::new(), hits: Vec::new() }
  }

  /// Finds glossary entries in `text`, longest source first and on word boundaries.
  ///
  /// Matching is case-insensitive, a term must not sit inside a longer word (`cat` does not match
  /// `category`), and a longer term claims its span before a shorter overlapping one (`Сокол-2`
  /// before `Сокол`, `New York City` before `New York`). Each pair is returned at most once, in
  /// text order.
  fn match_text(&mut self, text: &str, glossary: &[(String, String)]) -> Vec<(String, String)> {
    if text.is_empty() || self.terms.is_empty() {
      return Vec::new();
    }
    self.chars.clear();
    self.chars.extend(text.chars());
    self.claimed.clear();
    self.claimed.resize(self.chars.len(), false);
    self.hits.clear();

    for &(gi, ref range) in &self.terms {
      let term = &self.term_chars[range.clone()];
      claim_term_spans(&self.chars, term, &mut self.claimed, |start| {
        self.hits.push((start, gi));
      });
    }
    self.hits.sort_by_key(|&(start, gi)| (start, gi));

    let mut out: Vec<(String, String)> = Vec::with_capacity(self.hits.len());
    for &(_, gi) in &self.hits {
      let pair = &glossary[gi];
      if !out.contains(pair) {
        out.push(pair.clone());
      }
    }
    out
  }
}

#[cfg(test)]
fn match_glossary(text: &str, glossary: &[(String, String)]) -> Vec<(String, String)> {
  GlossaryIndex::new(glossary).match_text(text, glossary)
}

/// Compares two characters case-insensitively (`ß` and `SS` stay different).
fn chars_equal(a: char, b: char) -> bool {
  a == b || a.to_lowercase().eq(b.to_lowercase())
}

/// Whether `c` is part of a word for boundary checks.
fn is_word(c: char) -> bool {
  c.is_alphanumeric() || c == '_'
}

/// Records `text` as the next context line, with a speaker prefix and injection markers escaped.
fn push_history(history: &mut Vec<String>, speaker: Option<u32>, text: &str) {
  let text = text.trim();
  if text.is_empty() {
    return;
  }
  let mut out = String::with_capacity(text.len() + if speaker.is_some() { 6 } else { 0 });
  if let Some(s) = speaker {
    let _ = write!(out, "[S{:02}] ", s + 1);
  }
  escape_delimiters_into(text, &mut out);
  history.push(out);
}

/// The last `MAX_HISTORY` lines, oldest dropped until the block fits `MAX_CONTEXT_CHARS`.
fn context_block(history: &[String]) -> Option<String> {
  let max_history = MAX_HISTORY.clamp(2, 5);
  let mut chosen: Vec<&str> = Vec::with_capacity(max_history.min(history.len()));
  let mut total = 0;
  for line in history.iter().rev().take(max_history).map(String::as_str) {
    let len = line.chars().count();
    if !chosen.is_empty() && total + len + 1 > MAX_CONTEXT_CHARS {
      break;
    }
    total += len + 1;
    chosen.push(line);
  }
  if chosen.is_empty() {
    return None;
  }
  chosen.reverse();
  let mut block = chosen.join("\n");
  if total - 1 > MAX_CONTEXT_CHARS
    && let Some((cut, _)) = block.char_indices().nth(MAX_CONTEXT_CHARS)
  {
    block.truncate(cut);
  }
  (!block.is_empty()).then_some(block)
}

/// Builds translation options with matched glossary entries, optional source language, and
/// bounded prior context.
fn build_options(
  text: &str,
  target: &str,
  source: Option<&str>,
  glossary: &[(String, String)],
  glossary_index: &mut GlossaryIndex,
  history: &[String],
) -> TranslateOptions {
  let matched = glossary_index.match_text(text, glossary);
  let mut opts = TranslateOptions::new(target).glossary(matched);
  if let Some(source) = source {
    opts = opts.source(source);
  }
  if let Some(context) = context_block(history) {
    opts = opts.context(context);
  }
  opts
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DedupKey<'a> {
  text: &'a str,
  source: Option<&'a str>,
  target: &'a str,
  context: Option<&'a str>,
  glossary: &'a [(String, String)],
  max_tokens: usize,
}

fn dedup_key<'a>(text: &'a str, opts: &'a TranslateOptions) -> DedupKey<'a> {
  DedupKey {
    text,
    source: opts.source.as_deref(),
    target: opts.target.as_str(),
    context: opts.context.as_deref(),
    glossary: opts.glossary.as_slice(),
    max_tokens: opts.max_tokens,
  }
}

fn retry_options(opts: &mut TranslateOptions) {
  opts.context = None;
}

/// Bitmask for a non-Latin writing system that should not leak into Latin-script target subtitles
/// when it came from the source dialogue (`0` for Latin and other scripts).
fn non_latin_script_bit(c: char) -> u8 {
  match c {
    '\u{0400}'..='\u{04ff}' | '\u{0500}'..='\u{052f}' => 1 << 0, // cyr
    '\u{3040}'..='\u{309f}' | '\u{30a0}'..='\u{30ff}' => 1 << 1, // kana
    '\u{3400}'..='\u{4dbf}'
    | '\u{4e00}'..='\u{9fff}'
    | '\u{f900}'..='\u{faff}'
    | '\u{20000}'..='\u{2ffff}' => 1 << 2, // han
    '\u{ac00}'..='\u{d7af}' | '\u{1100}'..='\u{11ff}' | '\u{3130}'..='\u{318f}' => 1 << 3, // hangul
    '\u{0590}'..='\u{05ff}' => 1 << 4,                           // he
    '\u{0600}'..='\u{06ff}' | '\u{0750}'..='\u{077f}' => 1 << 5, // ar
    '\u{0e00}'..='\u{0e7f}' => 1 << 6,                           // th
    '\u{0900}'..='\u{097f}' => 1 << 7,                           // hi
    _ => 0,
  }
}

/// Reusable scratch buffers for `leaked_script_chars_with`.
#[derive(Default)]
struct LeakScratch {
  chars: Vec<char>,
  exempted: Vec<bool>,
  term_chars: Vec<char>,
  term_ranges: Vec<Range<usize>>,
}

/// Counts stray non-Latin characters in `hypothesis` that match a non-Latin script present in
/// `source`, excluding exact glossary target terms (longest first, case-insensitive, on word
/// boundaries). Always `0` for non-Latin targets (where Latin brand names and acronyms legitimately
/// stay untranslated).
#[cfg(test)]
fn leaked_script_chars(
  source: &str,
  hypothesis: &str,
  target_lang: &str,
  glossary: &[(String, String)],
) -> usize {
  let target_norm = normalize_code(target_lang);
  leaked_script_chars_with(
    source,
    hypothesis,
    target_norm.as_ref(),
    glossary,
    &mut LeakScratch::default(),
  )
}

fn leaked_script_chars_with(
  source: &str,
  hypothesis: &str,
  target_norm: &str,
  glossary: &[(String, String)],
  scratch: &mut LeakScratch,
) -> usize {
  if target_script(target_norm) != "lat" {
    return 0;
  }
  let src_mask = source.chars().fold(0u8, |mask, ch| mask | non_latin_script_bit(ch));
  if src_mask == 0 || !hypothesis.chars().any(|c| (non_latin_script_bit(c) & src_mask) != 0) {
    return 0;
  }
  scratch.chars.clear();
  scratch.chars.extend(hypothesis.chars());
  scratch.exempted.clear();
  scratch.exempted.resize(scratch.chars.len(), false);
  scratch.term_chars.clear();
  scratch.term_ranges.clear();
  for (_, dst) in glossary {
    let dst = dst.trim();
    if dst.chars().any(|c| non_latin_script_bit(c) != 0) {
      let start = scratch.term_chars.len();
      scratch.term_chars.extend(dst.chars());
      scratch.term_ranges.push(start..scratch.term_chars.len());
    }
  }
  // `sort_by_key` is stable, preserving glossary index order for equal lengths.
  scratch.term_ranges.sort_by_key(|r| std::cmp::Reverse(r.len()));
  for range in &scratch.term_ranges {
    let term = &scratch.term_chars[range.clone()];
    claim_term_spans(&scratch.chars, term, &mut scratch.exempted, |_| {});
  }
  scratch
    .chars
    .iter()
    .enumerate()
    .filter(|&(i, &c)| !scratch.exempted[i] && (non_latin_script_bit(c) & src_mask) != 0)
    .count()
}

fn hard_failures_count(
  source: &str,
  hypothesis: &str,
  source_lang: Option<&str>,
  target_norm: &str,
) -> usize {
  let direction = format!("{}->{target_norm}", source_lang.unwrap_or("unk"));
  let row = tag_translation("cue", &direction, "ep", source, hypothesis);
  let mut cached_mismatch: Option<bool> = None;
  row
    .tags
    .into_iter()
    .filter(|t| match t {
      ErrorTag::EmptyOutput | ErrorTag::PromptLeakage | ErrorTag::RepeatedSpan => true,
      ErrorTag::UntranslatedCopy => *cached_mismatch
        .get_or_insert_with(|| script_mismatch(&lid::strip_markup_and_events(source), target_norm)),
      ErrorTag::NegationMismatch | ErrorTag::DroppedNumber | ErrorTag::AddedNumber => false,
    })
    .count()
}

#[cfg(test)]
fn needs_retry(
  source: &str,
  hypothesis: &str,
  source_lang: Option<&str>,
  target_lang: &str,
  glossary: &[(String, String)],
) -> bool {
  let target_norm = normalize_code(target_lang);
  hard_failures_count(source, hypothesis, source_lang, target_norm.as_ref()) > 0
    || leaked_script_chars_with(
      source,
      hypothesis,
      target_norm.as_ref(),
      glossary,
      &mut LeakScratch::default(),
    ) > 0
}

#[cfg(test)]
fn should_adopt_retry(
  source: &str,
  original: &str,
  retry: &str,
  source_lang: Option<&str>,
  target_lang: &str,
  glossary: &[(String, String)],
) -> bool {
  let target_norm = normalize_code(target_lang);
  let mut scratch = LeakScratch::default();
  let old_hard = hard_failures_count(source, original, source_lang, target_norm.as_ref());
  let old_leak =
    leaked_script_chars_with(source, original, target_norm.as_ref(), glossary, &mut scratch);
  should_adopt_retry_with(
    source,
    retry,
    FailureCounts { hard: old_hard, leak: old_leak },
    source_lang,
    target_norm.as_ref(),
    glossary,
    &mut scratch,
  )
}

#[derive(Clone, Copy)]
struct FailureCounts {
  hard: usize,
  leak: usize,
}

fn should_adopt_retry_with(
  source: &str,
  retry: &str,
  old: FailureCounts,
  source_lang: Option<&str>,
  target_norm: &str,
  glossary: &[(String, String)],
  leak_scratch: &mut LeakScratch,
) -> bool {
  if retry.trim().is_empty() {
    return false;
  }
  let new_hard = hard_failures_count(source, retry, source_lang, target_norm);
  let new_leak = leaked_script_chars_with(source, retry, target_norm, glossary, leak_scratch);
  if new_hard == 0 && new_leak == 0 {
    return true;
  }
  new_hard < old.hard || (new_hard == old.hard && new_leak < old.leak)
}

fn dedup_translate<F>(items: &[(&str, &TranslateOptions)], translate: &mut F) -> Result<Vec<String>>
where
  F: FnMut(&[(&str, &TranslateOptions)]) -> Result<Vec<String>>,
{
  if items.is_empty() {
    return Ok(Vec::new());
  }
  let mut unique: Vec<(&str, &TranslateOptions)> = Vec::new();
  let mut last_use: Vec<usize> = Vec::new();
  let mut index_by_key: HashMap<DedupKey<'_>, usize> = HashMap::with_capacity(items.len());
  let mut map: Vec<usize> = Vec::with_capacity(items.len());
  for (item_idx, &(text, opts)) in items.iter().enumerate() {
    let key = dedup_key(text, opts);
    if let Some(&pos) = index_by_key.get(&key) {
      map.push(pos);
      last_use[pos] = item_idx;
    } else {
      let pos = unique.len();
      index_by_key.insert(key, pos);
      map.push(pos);
      last_use.push(item_idx);
      unique.push((text, opts));
    }
  }
  drop(index_by_key);
  let mut unique_out = translate(&unique)?;
  ensure!(
    unique_out.len() == unique.len(),
    "translator returned {} items for {} inputs",
    unique_out.len(),
    unique.len()
  );
  let mut out = Vec::with_capacity(map.len());
  for (item_idx, idx) in map.into_iter().enumerate() {
    if item_idx == last_use[idx] {
      out.push(std::mem::take(&mut unique_out[idx]));
    } else {
      out.push(unique_out[idx].clone());
    }
  }
  Ok(out)
}

fn translate_pending_with<F>(
  items: &mut [(&str, TranslateOptions)],
  translate: &mut F,
) -> Result<Vec<String>>
where
  F: FnMut(&[(&str, &TranslateOptions)]) -> Result<Vec<String>>,
{
  let mut out = {
    let batch: Vec<(&str, &TranslateOptions)> = items.iter().map(|(t, o)| (*t, o)).collect();
    dedup_translate(&batch, translate)?
  };

  let mut leak_scratch = LeakScratch::default();
  let mut flagged: Vec<(usize, usize, usize)> = Vec::new();
  for (i, ((text, opts), hyp)) in items.iter().zip(out.iter()).enumerate() {
    let target_norm = normalize_code(&opts.target);
    let old_hard = hard_failures_count(text, hyp, opts.source.as_deref(), target_norm.as_ref());
    let old_leak =
      leaked_script_chars_with(text, hyp, target_norm.as_ref(), &opts.glossary, &mut leak_scratch);
    if old_hard > 0 || old_leak > 0 {
      flagged.push((i, old_hard, old_leak));
    }
  }
  if flagged.is_empty() {
    return Ok(out);
  }

  for &(i, _, _) in &flagged {
    retry_options(&mut items[i].1);
  }
  let retried = {
    let retry_items: Vec<(&str, &TranslateOptions)> =
      flagged.iter().map(|&(i, _, _)| (items[i].0, &items[i].1)).collect();
    dedup_translate(&retry_items, translate)?
  };
  for ((i, old_hard, old_leak), retry_hyp) in flagged.into_iter().zip(retried) {
    let (src, opts) = &items[i];
    let target_norm = normalize_code(&opts.target);
    if should_adopt_retry_with(
      src,
      &retry_hyp,
      FailureCounts { hard: old_hard, leak: old_leak },
      opts.source.as_deref(),
      target_norm.as_ref(),
      &opts.glossary,
      &mut leak_scratch,
    ) {
      out[i] = retry_hyp;
    }
  }
  Ok(out)
}

struct Line<'a> {
  start_ms: u32,
  end_ms: u32,
  speaker: Option<u32>,
  text: &'a str,
}

fn translate_lines<'a, F>(
  lines: impl IntoIterator<Item = Line<'a>>,
  target: &str,
  source_hint: Option<&str>,
  glossary: &[(String, String)],
  translate: &mut F,
) -> Result<Vec<(usize, String)>>
where
  F: FnMut(&[(&str, &TranslateOptions)]) -> Result<Vec<String>>,
{
  let target_norm = normalize_code(target);
  let hint_norm = source_hint.map(normalize_code).filter(|s| s.as_ref() != target_norm.as_ref());
  let mut glossary_index = GlossaryIndex::new(glossary);
  let mut prev_speaker_lang: HashMap<Option<u32>, &'static str> = HashMap::new();
  let mut pending_indices: Vec<usize> = Vec::new();
  let mut pending_items: Vec<(&str, TranslateOptions)> = Vec::new();
  let mut history: Vec<String> = Vec::new();
  let mut prev_end_ms: Option<u32> = None;
  for (i, line) in lines.into_iter().enumerate() {
    if let Some(prev_end) = prev_end_ms
      && line.start_ms.saturating_sub(prev_end) > SCENE_GAP_MS
    {
      history.clear();
      prev_speaker_lang.clear();
    }
    prev_end_ms = Some(line.end_ms);
    let prev = prev_speaker_lang.get(&line.speaker).copied();
    let res = lid::classify_utterance(line.text, prev);
    if let Some(code) = confident_lang(&res) {
      prev_speaker_lang.insert(line.speaker, code);
    }
    if let Some(source) =
      decide_from_lid(&res, line.text, target_norm.as_ref(), hint_norm.as_deref())
    {
      let opts = build_options(line.text, target, source, glossary, &mut glossary_index, &history);
      pending_indices.push(i);
      pending_items.push((line.text, opts));
    }
    push_history(&mut history, line.speaker, line.text);
  }
  if pending_items.is_empty() {
    return Ok(Vec::new());
  }
  let translated = translate_pending_with(&mut pending_items, translate)?;
  Ok(pending_indices.into_iter().zip(translated).collect())
}

fn join_non_empty<'a>(items: impl Iterator<Item = &'a str>) -> String {
  items.map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
}

fn translate_cues_with<F>(
  input_cues: &[Cue],
  target: &str,
  source_hint: Option<&str>,
  glossary: &[(String, String)],
  translate: &mut F,
) -> Result<Translated>
where
  F: FnMut(&[(&str, &TranslateOptions)]) -> Result<Vec<String>>,
{
  let lines = input_cues.iter().map(|c| Line {
    start_ms: c.start,
    end_ms: c.end,
    speaker: None,
    text: &c.text,
  });
  let translated = translate_lines(lines, target, source_hint, glossary, translate)?;
  let mut out_cues: Vec<Cue> = Vec::with_capacity(input_cues.len());
  let mut t_iter = translated.into_iter().peekable();
  for (i, c) in input_cues.iter().enumerate() {
    if let Some((_, text)) = t_iter.next_if(|&(idx, _)| idx == i) {
      // Never invent word timestamps for translated text.
      out_cues.push(Cue {
        start: c.start,
        end: c.end,
        text,
        tokens: c.tokens.clone(),
        words: Vec::new(),
      });
    } else {
      out_cues.push(Cue {
        start: c.start,
        end: c.end,
        text: c.text.clone(),
        tokens: c.tokens.clone(),
        words: c.words.clone(),
      });
    }
  }
  let text = join_non_empty(out_cues.iter().map(|c| c.text.as_str()));
  Ok(Translated { text, utterances: Vec::new(), cues: out_cues })
}

/// Translates only non-target utterances or cues in `transcript`, preserving speaker IDs, start/end
/// timestamps, acoustic events (kept on `transcript.events`), and untimed fallback entries without
/// inventing translated word timestamps. Each utterance's language comes from
/// `lid::classify_utterance`, with the speaker's last confident language as context. Prior dialogue
/// context uses source text so all non-target cues can be batched together on the GPU.
pub fn transcript(
  transcript: &Transcript,
  input_cues: &[Cue],
  translator: &Translator,
  target: &str,
  source_hint: Option<&str>,
  glossary: &[(String, String)],
) -> Result<Translated> {
  let mut batch = |b: &[(&str, &TranslateOptions)]| Ok(translator.translate_batch_options(b)?);
  if !transcript.utterances.is_empty() {
    let mut out_utts: Vec<Utterance> = transcript.utterances.to_vec();
    let lines = transcript.utterances.iter().map(|u| Line {
      start_ms: u.start_ms,
      end_ms: u.end_ms,
      speaker: u.speaker,
      text: &u.text,
    });
    for (i, text) in translate_lines(lines, target, source_hint, glossary, &mut batch)? {
      out_utts[i].text = text;
    }
    let text = join_non_empty(out_utts.iter().map(|u| u.text.as_str()));
    let cues = subtitles::utterance_cues(&out_utts);
    return Ok(Translated { text, utterances: out_utts, cues });
  }

  translate_cues_with(input_cues, target, source_hint, glossary, &mut batch)
}

/// Corpus chrF score over the RU↔EN smoke fixture (orders 1..=6, whitespace excluded, β = 2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChrfScore {
  pub ru_en: f64,
  pub en_ru: f64,
  pub combined: f64,
}

/// Validates a tab-separated `id\tru\ten` fixture and returns the row count.
pub fn check_fixture(path: &Path) -> Result<usize> {
  let rows = read_tsv(path)?;
  for (id, (ru, en)) in &rows {
    ensure!(
      !ru.trim().is_empty() && !en.trim().is_empty(),
      "fixture row {id:?}: Russian and English text must be non-empty"
    );
  }
  Ok(rows.len())
}

/// Computes corpus chrF for `predictions_path` against `fixture_path`.
///
/// Intentionally kept separate from [`crate::metrics::corpus_chrf`]: this classic
/// `wavo eval-translation` scorer pools n-gram matches and denominators across all orders 1..=6
/// (including prediction n-grams from orders longer than the reference) before computing precision
/// and recall, and uses a smaller NFC table in [`compose_pair`]; `metrics::corpus_chrf` follows
/// Popović/SacreBLEU by averaging precision and recall per order that has reference n-grams.
pub fn score_chrf(fixture_path: &Path, predictions_path: &Path) -> Result<ChrfScore> {
  let fixture = read_tsv(fixture_path)?;
  let predictions = read_tsv(predictions_path)?;
  let mut missing: Vec<&str> =
    fixture.keys().filter(|k| !predictions.contains_key(*k)).map(String::as_str).collect();
  let mut unexpected: Vec<&str> =
    predictions.keys().filter(|k| !fixture.contains_key(*k)).map(String::as_str).collect();
  missing.sort_unstable();
  unexpected.sort_unstable();
  if !missing.is_empty() || !unexpected.is_empty() {
    bail!("prediction IDs differ: missing={missing:?}, unexpected={unexpected:?}");
  }

  let mut ru_en = [0u64; 3];
  let mut en_ru = [0u64; 3];
  for (id, (ru_ref, en_ref)) in &fixture {
    let (ru_pred, en_pred) = &predictions[id];
    ensure!(!en_pred.trim().is_empty(), "prediction {id:?} has an empty ru→en value");
    ensure!(!ru_pred.trim().is_empty(), "prediction {id:?} has an empty en→ru value");
    add_counts(&mut ru_en, &normalize_chrf(en_ref), &normalize_chrf(en_pred));
    add_counts(&mut en_ru, &normalize_chrf(ru_ref), &normalize_chrf(ru_pred));
  }
  let combined = [ru_en[0] + en_ru[0], ru_en[1] + en_ru[1], ru_en[2] + en_ru[2]];
  Ok(ChrfScore {
    ru_en: chrf_from_counts(ru_en),
    en_ru: chrf_from_counts(en_ru),
    combined: chrf_from_counts(combined),
  })
}

pub(crate) fn read_tsv(path: &Path) -> Result<HashMap<String, (String, String)>> {
  let text =
    std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
  let mut lines = text.lines();
  let header = lines.next().context("empty TSV file")?;
  ensure!(header.trim_end_matches('\r') == "id\tru\ten", "expected columns id, ru, en");
  let mut rows = HashMap::new();
  for (idx, line) in lines.enumerate() {
    let line = line.trim_end_matches('\r');
    if line.is_empty() {
      continue;
    }
    let cols: Vec<&str> = line.split('\t').collect();
    if cols.len() != 3 {
      bail!("line {}: expected three tab-separated fields", idx + 2);
    }
    let id = cols[0];
    ensure!(!id.is_empty(), "line {}: missing id", idx + 2);
    ensure!(!rows.contains_key(id), "line {}: duplicate id {id:?}", idx + 2);
    rows.insert(id.to_string(), (cols[1].to_string(), cols[2].to_string()));
  }
  ensure!(!rows.is_empty(), "fixture has no examples");
  Ok(rows)
}

/// Folds common decomposed Cyrillic and Latin combining pairs into NFC without external crates,
/// lowercases, and strips all Unicode whitespace.
fn normalize_chrf(text: &str) -> Vec<char> {
  let src: Vec<char> = text.chars().collect();
  let mut out = Vec::with_capacity(src.len());
  let mut i = 0;
  while i < src.len() {
    let c = src[i];
    let composed = src.get(i + 1).and_then(|&n| compose_pair(c, n));
    let ch = if let Some(comp) = composed {
      i += 2;
      comp
    } else {
      i += 1;
      c
    };
    for lc in ch.to_lowercase() {
      if !lc.is_whitespace() {
        out.push(lc);
      }
    }
  }
  out
}

fn compose_pair(base: char, mark: char) -> Option<char> {
  Some(match (base, mark) {
    ('и', '\u{0306}') => 'й',
    ('И', '\u{0306}') => 'Й',
    ('е', '\u{0308}') => 'ё',
    ('Е', '\u{0308}') => 'Ё',
    ('a', '\u{0301}') => 'á',
    ('A', '\u{0301}') => 'Á',
    ('e', '\u{0301}') => 'é',
    ('E', '\u{0301}') => 'É',
    ('i', '\u{0301}') => 'í',
    ('I', '\u{0301}') => 'Í',
    ('o', '\u{0301}') => 'ó',
    ('O', '\u{0301}') => 'Ó',
    ('u', '\u{0301}') => 'ú',
    ('U', '\u{0301}') => 'Ú',
    ('n', '\u{0303}') => 'ñ',
    ('N', '\u{0303}') => 'Ñ',
    ('a', '\u{0308}') => 'ä',
    ('A', '\u{0308}') => 'Ä',
    ('o', '\u{0308}') => 'ö',
    ('O', '\u{0308}') => 'Ö',
    ('u', '\u{0308}') => 'ü',
    ('U', '\u{0308}') => 'Ü',
    ('c', '\u{0327}') => 'ç',
    ('C', '\u{0327}') => 'Ç',
    _ => return None,
  })
}

fn add_counts(total: &mut [u64; 3], reference: &[char], prediction: &[char]) {
  for order in 1..=CHRF_MAX_ORDER {
    let mut ref_counts: HashMap<&[char], u64> = HashMap::new();
    let mut pred_counts: HashMap<&[char], u64> = HashMap::new();
    if reference.len() >= order {
      for w in reference.windows(order) {
        *ref_counts.entry(w).or_default() += 1;
      }
      total[2] += (reference.len() - order + 1) as u64;
    }
    if prediction.len() >= order {
      for w in prediction.windows(order) {
        *pred_counts.entry(w).or_default() += 1;
      }
      total[1] += (prediction.len() - order + 1) as u64;
    }
    for (gram, p_count) in pred_counts {
      if let Some(&r_count) = ref_counts.get(gram) {
        total[0] += p_count.min(r_count);
      }
    }
  }
}

fn chrf_from_counts(total: [u64; 3]) -> f64 {
  let [matches, pred_ngrams, ref_ngrams] = total;
  let precision = if pred_ngrams > 0 { matches as f64 / pred_ngrams as f64 } else { 0.0 };
  let recall = if ref_ngrams > 0 { matches as f64 / ref_ngrams as f64 } else { 0.0 };
  if precision + recall == 0.0 {
    return 0.0;
  }
  let b2 = CHRF_BETA * CHRF_BETA;
  100.0 * (1.0 + b2) * precision * recall / (b2 * precision + recall)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn glossary_parses_pairs_and_files() {
    let mut terms = Vec::new();
    parse_glossary("Резидентура=Rezidentura, Сокол->Falcon, КГБ→KGB", &mut terms).unwrap();
    assert_eq!(
      terms,
      vec![
        ("Резидентура".into(), "Rezidentura".into()),
        ("Сокол".into(), "Falcon".into()),
        ("КГБ".into(), "KGB".into()),
      ]
    );
    let path = std::env::temp_dir().join(format!("wavo-glossary-{}.txt", std::process::id()));
    std::fs::write(&path, "# comment\nСокол=Hawk\n\nБерлин→Berlin\n").unwrap();
    parse_glossary(&format!("@{}", path.display()), &mut terms).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(terms[1], ("Сокол".into(), "Hawk".into()));
    assert_eq!(terms[3], ("Берлин".into(), "Berlin".into()));
    assert!(parse_glossary("badentry", &mut terms).is_err());
  }

  #[test]
  fn chrf_self_score_and_known_values() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/translation/eval-v1.tsv");
    assert_eq!(check_fixture(&fixture).unwrap(), 12);
    let self_score = score_chrf(&fixture, &fixture).unwrap();
    assert!((self_score.ru_en - 100.0).abs() < 1e-9);
    assert!((self_score.en_ru - 100.0).abs() < 1e-9);
    assert!((self_score.combined - 100.0).abs() < 1e-9);

    // Decomposed Cyrillic matches composed Cyrillic exactly.
    assert_eq!(normalize_chrf("и\u{0306} е\u{0308}"), vec!['й', 'ё']);

    // Classic score_chrf pools counts across orders 1..=6 (including prediction n-grams past the
    // reference length), so it intentionally differs from metrics::corpus_chrf's per-order
    // Popović/SacreBLEU average on unequal-length pairs.
    let mut pooled = [0u64; 3];
    add_counts(&mut pooled, &normalize_chrf("aaa"), &normalize_chrf("aaaaa"));
    let classic = chrf_from_counts(pooled);
    let standard =
      crate::metrics::corpus_chrf(&[("aaa", "aaaaa")], crate::metrics::ChrfConfig::default());
    assert!((classic - 1000.0 / 13.0).abs() < 1e-9, "{classic}");
    assert!((standard - 100.0 * 215.0 / 262.0).abs() < 1e-9, "{standard}");
    assert!((classic - standard).abs() > 5.0);
  }

  #[test]
  fn translate_lines_tracks_history_resets_scenes_and_skips_target() {
    let lines = [
      Line {
        start_ms: 0,
        end_ms: 1000,
        speaker: Some(0),
        text: "The meeting starts at nine in the morning.",
      },
      Line {
        start_ms: 1200,
        end_ms: 2200,
        speaker: Some(1),
        text: "Поезд отправляется с платформы 12.",
      },
      Line {
        start_ms: 15_000,
        end_ms: 16_000,
        speaker: Some(1),
        text: "Привет, как дела? Что ты делаешь сегодня вечером?",
      },
    ];
    let mut seen: Vec<(String, Option<String>, Option<String>)> = Vec::new();
    let out = translate_lines(lines, "en", None, &[], &mut |batch| {
      seen.extend(batch.iter().map(|(t, o)| (t.to_string(), o.source.clone(), o.context.clone())));
      Ok(
        batch
          .iter()
          .enumerate()
          .map(|(idx, _)| if idx == 0 { "Train departs at 12." } else { "Rain expected tomorrow." })
          .map(str::to_string)
          .collect(),
      )
    })
    .unwrap();

    assert_eq!(out.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![1, 2]);
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].1.as_deref(), Some("ru"));
    assert_eq!(seen[0].2.as_deref(), Some("[S01] The meeting starts at nine in the morning."));
    // Gap from 2200 ms to 15000 ms exceeds SCENE_GAP_MS, so prior context is cleared.
    assert_eq!(seen[1].1.as_deref(), Some("ru"));
    assert_eq!(seen[1].2, None);
    assert_eq!(out[0].1, "Train departs at 12.");
    assert_eq!(out[1].1, "Rain expected tomorrow.");
  }

  fn decide(
    text: &str,
    target: &str,
    prev: Option<&str>,
    hint: Option<&str>,
  ) -> Option<Option<String>> {
    decide_source(text, target, prev, hint)
  }

  #[test]
  fn classification_decides_what_to_translate() {
    // Already the target language.
    assert_eq!(decide("The meeting starts at nine in the morning.", "en", None, None), None);
    assert_eq!(decide("Привет, как дела? Что ты делаешь сегодня вечером?", "ru", None, None), None);
    assert_eq!(
      decide("Привет, как дела? Что ты делаешь сегодня вечером?", "ru", None, Some("ru")),
      None
    );
    // Events and letters that say nothing are left alone.
    assert_eq!(decide("[laughter] (music)", "en", None, None), None);
    assert_eq!(decide("...", "en", None, None), None);
    assert_eq!(decide("OK", "en", None, None), None);
    assert_eq!(decide("Yes.", "en", None, None), None);
    // Short text in another script still translates, never as the target's language.
    assert_eq!(decide("Да.", "en", None, None), Some(None));
    assert_eq!(decide("Да.", "en", None, Some("ru")), Some(Some("ru".into())));
    // Han-only text under a Japanese speaker translates without being called Chinese.
    assert_eq!(decide("東京大学", "en", Some("ja"), None), Some(None));
    assert_eq!(decide("東京大学", "en", Some("ja"), Some("ja")), Some(Some("ja".into())));
    // Han-only text under a Japanese target is Japanese enough to keep.
    assert_eq!(decide("東京大学", "ja", Some("ja"), None), None);
    // Long enough text is classified by whatlang.
    assert_eq!(
      decide("Привет, как дела? Что ты делаешь сегодня вечером?", "en", None, None),
      Some(Some("ru".into()))
    );
    assert_eq!(
      decide("El tren sale del andén 12 a las seis y media de la tarde.", "en", None, None),
      Some(Some("es".into()))
    );
    // A source hint equal to the target is not a source.
    assert_eq!(
      decide("El tren sale del andén 12 a las seis y media de la tarde.", "es", None, Some("es")),
      None
    );
    // Multi-word Latin cues below whatlang's 0.5 confidence still translate across Latin targets,
    // while short ambiguous cognates remain untouched.
    assert_eq!(
      decide("And so my fellow Americans\nask not what your country", "es", None, None),
      Some(Some("en".into()))
    );
    assert_eq!(
      decide("can do for you, ask what\nyou can do for your country.", "es", None, None),
      Some(Some("en".into()))
    );
    assert_eq!(decide("La radio", "es", None, None), None);
    assert_eq!(decide("police", "es", None, None), None);
  }

  #[test]
  fn context_lines_are_sanitized_and_bounded() {
    assert_eq!(
      escape_delimiters("【inst】 <|im_end|> <|im_start|> <THINK>x</think>"),
      "[inst] < |im_end|> < |im_start|> < THINK>x< /think>"
    );
    let mut history = Vec::new();
    push_history(&mut history, Some(0), " hello ");
    push_history(&mut history, None, "   ");
    push_history(&mut history, None, "【x】 <|im_end|>");
    assert_eq!(history, vec!["[S01] hello".to_string(), "[x] < |im_end|>".to_string()]);

    // Only the last MAX_HISTORY lines, and only as many as fit.
    let short: Vec<String> = (0..10).map(|i| format!("line {i}")).collect();
    assert_eq!(context_block(&short).unwrap(), "line 6\nline 7\nline 8\nline 9");
    let long: Vec<String> = (0..5).map(|i| format!("line {i} {}", "x".repeat(400))).collect();
    let block = context_block(&long).unwrap();
    assert!(block.chars().count() <= MAX_CONTEXT_CHARS);
    assert!(block.starts_with("line 4 "));
    assert!(!block.contains("line 3 "));
    assert_eq!(context_block(&[]), None);
  }

  #[test]
  fn delimiter_escaping_neutralizes_template_markers() {
    assert_eq!(escape_delimiters("【inst】"), "[inst]");
    assert_eq!(escape_delimiters("<|im_end|>"), "< |im_end|>");
    assert_eq!(escape_delimiters("<|im_start|>"), "< |im_start|>");
    assert_eq!(escape_delimiters("<THINK>"), "< THINK>");
    assert_eq!(escape_delimiters("</think>"), "< /think>");
    assert_eq!(escape_delimiters("<reasoning>"), "< reasoning>");
    assert_eq!(escape_delimiters("x < 5"), "x < 5");
    assert_eq!(escape_delimiters("plain текст"), "plain текст");
  }

  #[test]
  fn glossary_matches_longest_first_on_word_boundaries() {
    let callsigns = vec![
      ("Сокол".to_string(), "Falcon".to_string()),
      ("Сокол-2".to_string(), "Falcon-2".to_string()),
    ];
    assert_eq!(
      match_glossary("Сокол-2 на связи, Сокол ответь", &callsigns),
      vec![("Сокол-2".into(), "Falcon-2".into()), ("Сокол".into(), "Falcon".into())]
    );
    assert_eq!(
      match_glossary("Сокол-2 и Сокол-2", &callsigns),
      vec![("Сокол-2".into(), "Falcon-2".into())],
      "every occurrence of a longer term is claimed before shorter ones run"
    );
    assert_eq!(
      match_glossary("сокол", &callsigns),
      vec![("Сокол".into(), "Falcon".into())],
      "matching is case-insensitive"
    );
    assert_eq!(
      match_glossary("Соколов ждёт", &callsigns),
      Vec::new(),
      "a term inside a longer word does not match"
    );

    let cities = vec![
      ("New York".to_string(), "Нью-Йорк".to_string()),
      ("New York City".to_string(), "Нью-Йорк-Сити".to_string()),
    ];
    assert_eq!(
      match_glossary("New York City, then New York", &cities),
      vec![
        ("New York City".into(), "Нью-Йорк-Сити".into()),
        ("New York".into(), "Нью-Йорк".into()),
      ]
    );
    assert_eq!(
      match_glossary("new york", &cities),
      vec![("New York".into(), "Нью-Йорк".into())],
      "matching is case-insensitive"
    );

    let animals = vec![("cat".to_string(), "кот".to_string())];
    assert_eq!(
      match_glossary("a cat, then the category and the cat", &animals),
      vec![("cat".into(), "кот".into())],
      "repeated terms are deduplicated"
    );
    assert_eq!(match_glossary("concatenate", &animals), Vec::new());
    assert_eq!(
      match_glossary("который", &[("кот".to_string(), "cat".to_string())]),
      Vec::new(),
      "Cyrillic boundaries are Unicode-aware"
    );

    // Reusing one GlossaryIndex across long, short, and duplicate-hit cues produces identical
    // longest-first results with no stale state.
    let mut index = GlossaryIndex::new(&callsigns);
    assert_eq!(
      index.match_text("Сокол-2 на связи, Сокол ответь и Сокол-2", &callsigns),
      vec![("Сокол-2".into(), "Falcon-2".into()), ("Сокол".into(), "Falcon".into())]
    );
    assert_eq!(index.match_text("сокол", &callsigns), vec![("Сокол".into(), "Falcon".into())]);
    assert_eq!(index.match_text("тишина", &callsigns), Vec::new());
    let mut empty = GlossaryIndex::new(&[]);
    assert_eq!(empty.match_text("Сокол-2", &[]), Vec::new());
  }

  #[test]
  fn dedup_batches_identical_requests_once() {
    let opts_a = TranslateOptions::new("en").source("ru");
    let opts_b = TranslateOptions::new("en").source("ru").context("prev");
    let opts_g =
      TranslateOptions::new("en").source("ru").glossary(vec![("Сокол".into(), "Falcon".into())]);
    let opts_m = TranslateOptions::new("en").source("ru").max_tokens(64);
    let mut items: Vec<(&str, TranslateOptions)> = vec![
      ("Привет", opts_a.clone()),
      ("Пока", opts_b),
      ("Привет", opts_a.clone()),
      ("Спасибо", opts_a.clone()),
      ("Привет", opts_g),
      ("Привет", opts_m),
      ("Привет", opts_a),
    ];
    type Call = (String, Option<String>, Option<String>, usize, usize);
    let mut calls: Vec<Vec<Call>> = Vec::new();
    let mut translate = |batch: &[(&str, &TranslateOptions)]| -> Result<Vec<String>> {
      calls.push(
        batch
          .iter()
          .map(|(t, o)| {
            (t.to_string(), o.source.clone(), o.context.clone(), o.glossary.len(), o.max_tokens)
          })
          .collect(),
      );
      Ok(
        batch
          .iter()
          .map(|(t, o)| match (*t, o.glossary.len(), o.max_tokens) {
            ("Привет", 1, _) => "Hi (glossary)",
            ("Привет", _, 64) => "Hi (64)",
            ("Привет", _, _) => "Hi",
            ("Пока", _, _) => "Bye",
            ("Спасибо", _, _) => "Thanks",
            (other, _, _) => other,
          })
          .map(str::to_string)
          .collect(),
      )
    };
    let out = translate_pending_with(&mut items, &mut translate).unwrap();
    assert_eq!(calls.len(), 1, "only one backend call");
    assert_eq!(calls[0].len(), 5, "deduped to 5 unique items");
    assert_eq!(out, vec!["Hi", "Bye", "Hi", "Thanks", "Hi (glossary)", "Hi (64)", "Hi"]);
  }

  #[test]
  fn guard_retries_empty_leakage_and_repeat_without_context() {
    let glossary = vec![("мир".to_string(), "world".to_string())];
    let mk = |with_glossary: bool| {
      let opts = TranslateOptions::new("en").source("ru").context("scene history").max_tokens(128);
      if with_glossary { opts.glossary(glossary.clone()) } else { opts }
    };

    let mut items: Vec<(&str, TranslateOptions)> = vec![
      ("clean", mk(false)),
      ("empty", mk(false)),
      ("leak", mk(false)),
      ("repeat", mk(false)),
      ("Привет мир", mk(true)),
      ("worse", mk(false)),
    ];

    type Call = (String, Option<String>, Option<String>, String, usize, usize);
    let mut calls: Vec<Vec<Call>> = Vec::new();
    let mut translate = |batch: &[(&str, &TranslateOptions)]| -> Result<Vec<String>> {
      calls.push(
        batch
          .iter()
          .map(|(t, o)| {
            (
              t.to_string(),
              o.source.clone(),
              o.context.clone(),
              o.target.clone(),
              o.glossary.len(),
              o.max_tokens,
            )
          })
          .collect(),
      );
      Ok(
        batch
          .iter()
          .map(|(t, o)| {
            if o.context.is_some() {
              match *t {
                "clean" => "Fine".to_string(),
                "empty" => "   ".to_string(),
                "leak" => "【Constraints】 leaked".to_string(),
                "repeat" => "I am fine I am fine I am fine".to_string(),
                "Привет мир" => "Привет мир".to_string(),
                "worse" => "【Constraints】 still bad".to_string(),
                _ => "ok".to_string(),
              }
            } else {
              match *t {
                "empty" => "Hello".to_string(),
                "leak" => "Clean answer".to_string(),
                "repeat" => "I am fine".to_string(),
                "Привет мир" => "Hello world".to_string(),
                "worse" => "   ".to_string(),
                _ => "unexpected".to_string(),
              }
            }
          })
          .collect(),
      )
    };

    let out = translate_pending_with(&mut items, &mut translate).unwrap();

    assert_eq!(calls.len(), 2, "main batch + one retry batch");
    // first call has all 6 items with context
    assert_eq!(calls[0].len(), 6);
    assert!(calls[0].iter().all(|(_, _, ctx, _, _, _)| ctx.as_deref() == Some("scene history")));

    // retry call only flagged items, without context, preserving target/source/glossary/max_tokens
    let retry_texts: Vec<&str> = calls[1].iter().map(|(t, _, _, _, _, _)| t.as_str()).collect();
    assert_eq!(retry_texts, vec!["empty", "leak", "repeat", "Привет мир", "worse"]);
    assert!(calls[1].iter().all(|(_, _, ctx, _, _, _)| ctx.is_none()), "retry must drop context");
    assert!(calls[1].iter().all(|(_, src, _, tgt, _, max_tok)| src.as_deref() == Some("ru")
      && tgt == "en"
      && *max_tok == 128));
    assert_eq!(calls[1][3].4, 1, "glossary preserved on retry");

    assert_eq!(out[0], "Fine", "clean cue never retried/replaced");
    assert_eq!(out[1], "Hello", "empty output retried and adopted");
    assert_eq!(out[2], "Clean answer", "prompt leakage retried and adopted");
    assert_eq!(out[3], "I am fine", "repeated span retried and adopted");
    assert_eq!(out[4], "Hello world", "cross-script untranslated copy retried and adopted");
    assert_eq!(out[5], "【Constraints】 still bad", "worse retry is ignored");
  }

  #[test]
  fn ambiguous_english_lines_stay_untranslated_for_en_target() {
    for line in [
      "Be home for dinner.",
      "We talked about it?",
      "It's me. Forgot my keys.",
      "Let me put it a different way.",
    ] {
      assert_eq!(decide_source(line, "en", None, None), None, "{line}");
      assert_eq!(decide_source(line, "en", None, Some("en")), None, "{line}");
      assert_eq!(decide_source(line, "en", None, Some("fr")), Some(Some("fr".into())), "{line}");
    }
  }

  #[test]
  fn partial_foreign_script_leak_retries_and_respects_glossary() {
    let src = "ВМС модернизировала вин класса Акул.";
    let leaked = "The Navy modernized the Aкул-class submarines.";
    let clean = "The Navy modernized the Akula-class submarines.";
    let less = "The Navy modernized the Aк-class submarines.";
    assert_eq!(leaked_script_chars(src, leaked, "en", &[]), 3);
    assert!(needs_retry(src, leaked, Some("ru"), "en", &[]));
    assert!(should_adopt_retry(src, leaked, clean, Some("ru"), "en", &[]));
    assert!(should_adopt_retry(src, leaked, less, Some("ru"), "en", &[]));
    assert!(!should_adopt_retry(src, leaked, leaked, Some("ru"), "en", &[]));

    // Explicit glossary target preserving source script is exempted only on its exact term span,
    // never across stray occurrences of the same letters elsewhere in the cue.
    let glossary = vec![("Акул".to_string(), "Aкул".to_string())];
    assert_eq!(leaked_script_chars(src, leaked, "en", &glossary), 0);
    assert!(!needs_retry(src, leaked, Some("ru"), "en", &glossary));
    let mixed_stray = "The Aкул-class has a stray лук.";
    assert_eq!(leaked_script_chars(src, mixed_stray, "en", &glossary), 3);
    assert!(needs_retry(src, mixed_stray, Some("ru"), "en", &glossary));

    // Reusing LeakScratch across differing glossaries and clean/leaking cues leaves no stale state.
    let mut scratch = LeakScratch::default();
    assert_eq!(leaked_script_chars_with(src, leaked, "en", &[], &mut scratch), 3);
    assert_eq!(leaked_script_chars_with(src, clean, "en", &[], &mut scratch), 0);
    assert_eq!(leaked_script_chars_with(src, leaked, "en", &glossary, &mut scratch), 0);
    assert_eq!(leaked_script_chars_with(src, mixed_stray, "en", &glossary, &mut scratch), 3);
    let other_glossary = vec![("лук".to_string(), "лук".to_string())];
    assert_eq!(leaked_script_chars_with(src, mixed_stray, "en", &other_glossary, &mut scratch), 3);

    // Latin names in non-Latin targets stay untouched.
    assert!(!needs_retry("P3 Quattro", "Изучите P3 Quattro.", Some("en"), "ru", &[]));
  }

  #[test]
  fn transcript_cues_preserve_untranslated_words_and_clear_translated_words() {
    let cues = vec![
      Cue {
        start: 0,
        end: 1500,
        text: "The meeting starts at nine in the morning.".into(),
        tokens: 0..8,
        words: vec![(0, 400, "The".into()), (400, 900, "meeting".into())],
      },
      Cue {
        start: 1600,
        end: 3200,
        text: "Поезд отправляется с платформы 12.".into(),
        tokens: 8..13,
        words: vec![(1600, 2100, "Поезд".into()), (2100, 2800, "отправляется".into())],
      },
      Cue {
        start: 3300,
        end: 4800,
        text: "See you tomorrow evening.".into(),
        tokens: 13..17,
        words: vec![(3300, 3800, "See".into()), (3800, 4800, "tomorrow".into())],
      },
    ];
    let mut calls = 0usize;
    let out = translate_cues_with(&cues, "en", None, &[], &mut |batch| {
      calls += 1;
      assert_eq!(batch.len(), 1);
      assert_eq!(batch[0].0, "Поезд отправляется с платформы 12.");
      Ok(vec!["The train departs from platform 12.".into()])
    })
    .unwrap();
    assert_eq!(calls, 1);
    assert!(out.utterances.is_empty());
    assert_eq!(out.cues.len(), 3);
    assert_eq!(out.cues[0].text, cues[0].text);
    assert_eq!(out.cues[0].tokens, 0..8);
    assert_eq!(out.cues[0].words, cues[0].words);
    assert_eq!(out.cues[1].start, 1600);
    assert_eq!(out.cues[1].end, 3200);
    assert_eq!(out.cues[1].tokens, 8..13);
    assert_eq!(out.cues[1].text, "The train departs from platform 12.");
    assert!(out.cues[1].words.is_empty());
    assert_eq!(out.cues[2].text, cues[2].text);
    assert_eq!(out.cues[2].tokens, 13..17);
    assert_eq!(out.cues[2].words, cues[2].words);
    assert_eq!(
      out.text,
      "The meeting starts at nine in the morning. The train departs from platform 12. See you tomorrow evening."
    );

    // When every cue is already in the target language, the translator is skipped and words stay.
    let kept = translate_cues_with(&cues[..1], "en", None, &[], &mut |_| {
      panic!("translator should not be called for target-language cues")
    })
    .unwrap();
    assert_eq!(kept.cues.len(), 1);
    assert_eq!(kept.cues[0].words, cues[0].words);
  }
}
