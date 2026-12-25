// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::unicode::is_mark;

/// Hand-rolled `hunyuan-dense` pre-tokenizer mirroring `tokenizer.json`:
/// 1. Isolate runs of 1..=3 Unicode numeric chars (`\p{N}{1,3}`).
/// 2. Isolate runs of CJK / Hiragana / Katakana (`[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+`).
/// 3. Apply the byte-BPE word/punctuation/whitespace split within each remaining span.
pub(crate) fn hunyuan_pieces(text: &str) -> Vec<&str> {
  let mut out = Vec::new();
  let mut chars = text.char_indices().peekable();
  let mut plain_start = 0;
  let mut plain_end = 0;
  while let Some(&(i, c)) = chars.peek() {
    if c.is_numeric() {
      if plain_end > plain_start {
        split_word_punct_ws(&text[plain_start..plain_end], &mut out);
      }
      let num_start = i;
      let mut num_end = i;
      let mut count = 0;
      while count < 3
        && let Some(&(j, nc)) = chars.peek()
        && nc.is_numeric()
      {
        chars.next();
        num_end = j + nc.len_utf8();
        count += 1;
      }
      out.push(&text[num_start..num_end]);
      plain_start = num_end;
      plain_end = num_end;
    } else if is_cjk(c) {
      if plain_end > plain_start {
        split_word_punct_ws(&text[plain_start..plain_end], &mut out);
      }
      let cjk_start = i;
      let mut cjk_end = i;
      while let Some(&(j, cc)) = chars.peek()
        && is_cjk(cc)
      {
        chars.next();
        cjk_end = j + cc.len_utf8();
      }
      out.push(&text[cjk_start..cjk_end]);
      plain_start = cjk_end;
      plain_end = cjk_end;
    } else {
      chars.next();
      plain_end = i + c.len_utf8();
    }
  }
  if plain_end > plain_start {
    split_word_punct_ws(&text[plain_start..plain_end], &mut out);
  }
  out
}

pub(super) fn is_cjk(c: char) -> bool {
  matches!(c, '\u{4e00}'..='\u{9fa5}' | '\u{3040}'..='\u{309f}' | '\u{30a0}'..='\u{30ff}')
}

fn is_ascii_punct_prefix(c: char) -> bool {
  matches!(
    c,
    '!'
      | '"'
      | '#'
      | '$'
      | '%'
      | '&'
      | '\''
      | '('
      | ')'
      | '*'
      | '+'
      | ','
      | '-'
      | '.'
      | '/'
      | ':'
      | ';'
      | '<'
      | '='
      | '>'
      | '?'
      | '@'
      | '['
      | '\\'
      | ']'
      | '^'
      | '_'
      | '`'
      | '{'
      | '|'
      | '}'
      | '~'
  )
}

pub(super) fn is_unicode_punct(c: char) -> bool {
  c.is_ascii_punctuation()
    || matches!(
      c,
      '\u{00a1}'..='\u{00bf}'
        | '\u{2000}'..='\u{206f}'
        | '\u{3000}'..='\u{303f}'
        | '\u{ff01}'..='\u{ff0f}'
        | '\u{ff1a}'..='\u{ff20}'
        | '\u{ff3b}'..='\u{ff40}'
        | '\u{ff5b}'..='\u{ff65}'
    )
}

fn is_letter_or_mark(c: char) -> bool {
  c.is_alphabetic() || is_mark(c)
}

fn is_symbol(c: char) -> bool {
  matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '`' | '|' | '~')
    || matches!(c, '\u{00a2}'..='\u{00a9}' | '\u{2190}'..='\u{2bff}')
}

fn is_punct_or_symbol(c: char) -> bool {
  is_unicode_punct(c) || is_symbol(c)
}

fn is_newline(c: char) -> bool {
  c == '\r' || c == '\n'
}

/// Stage 3 regex:
/// `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|
/// ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub(super) fn split_word_punct_ws<'a>(text: &'a str, out: &mut Vec<&'a str>) {
  let cs: Vec<(usize, char)> = text.char_indices().collect();
  let at = |i: usize| cs.get(i).map(|x| x.1);
  let mut i = 0;
  while i < cs.len() {
    let c = cs[i].1;
    let end = if is_ascii_punct_prefix(c) && at(i + 1).is_some_and(|n| n.is_ascii_alphabetic()) {
      let mut j = i + 2;
      while at(j).is_some_and(|n| n.is_ascii_alphabetic()) {
        j += 1;
      }
      j
    } else if is_letter_or_mark(c)
      || (!is_newline(c) && !is_punct_or_symbol(c) && at(i + 1).is_some_and(is_letter_or_mark))
    {
      let mut j = if is_letter_or_mark(c) { i + 1 } else { i + 2 };
      while at(j).is_some_and(is_letter_or_mark) {
        j += 1;
      }
      j
    } else if is_punct_or_symbol(c) || (c == ' ' && at(i + 1).is_some_and(is_punct_or_symbol)) {
      let mut j = if is_punct_or_symbol(c) { i + 1 } else { i + 2 };
      while at(j).is_some_and(is_punct_or_symbol) {
        j += 1;
      }
      while at(j).is_some_and(is_newline) {
        j += 1;
      }
      j
    } else if c.is_whitespace() {
      let mut j = i;
      let mut last_nl = None;
      while at(j).is_some_and(char::is_whitespace) {
        if at(j).is_some_and(is_newline) {
          last_nl = Some(j + 1);
        }
        j += 1;
      }
      if let Some(nl) = last_nl {
        nl
      } else if j == cs.len() || j == i + 1 {
        j
      } else {
        // `\s+(?!\S)` leaves the final whitespace char attached to the next token when possible.
        j - 1
      }
    } else {
      i + 1
    };
    let start_b = cs[i].0;
    let end_b = cs.get(end).map_or(text.len(), |x| x.0);
    out.push(&text[start_b..end_b]);
    i = end;
  }
}

/// GELU in the tanh form (`gelu_pytorch_tanh`), as the Gemma kernels compute it.
pub(super) fn gelu_tanh(x: f32) -> f32 {
  let k = (2.0 / std::f32::consts::PI).sqrt();
  0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
}

/// The decode action of one vocabulary entry, shared by the Gemma tokenizers: text (with `▁`
/// already a space), a byte-fallback token, or nothing to print.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum DecodePiece {
  Text(Box<str>),
  Byte(u8),
  Ignore,
}

/// The text of `ids`: text pieces as their bytes, byte tokens as their byte; control, unused
/// and unknown tokens print nothing, and ids past the vocabulary are skipped.
pub(super) fn decode_pieces(pieces: &[DecodePiece], ids: &[u32]) -> String {
  let mut bytes = Vec::new();
  for &id in ids {
    match pieces.get(id as usize) {
      Some(DecodePiece::Text(text)) => bytes.extend_from_slice(text.as_bytes()),
      Some(DecodePiece::Byte(b)) => bytes.push(*b),
      Some(DecodePiece::Ignore) | None => {}
    }
  }
  String::from_utf8_lossy(&bytes).into_owned()
}
