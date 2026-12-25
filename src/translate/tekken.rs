// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Tekken's (Mistral) pre-tokenizer: the pieces of the regex its `tokenizer.json` uses, before the
//! byte-level BPE merges them.
//!
//! ```text
//! [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//!   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//!   |\p{N}
//!   | ?[^\s\p{L}\p{N}]+[\r\n/]*
//!   |\s*[\r\n]+
//!   |\s+(?!\S)
//!   |\s+
//! ```
//!
//! The two word alternatives split a run at its case changes (`HelloWorld` -> `Hello`, `World`),
//! as the Mistral tokenizer does.

use crate::whisper::tokenizer::is_letter;

/// Splits `text` into the pieces Tekken's pre-tokenizer yields, in order and without loss.
pub(crate) fn pieces(text: &str) -> Vec<&str> {
  let cs: Vec<(usize, char)> = text.char_indices().collect();
  let mut out = Vec::new();
  let mut i = 0;
  while i < cs.len() {
    // Every character matches some alternative; `max` only guards against a splitter bug.
    let end = next(&cs, i).max(i + 1);
    let start = cs[i].0;
    let stop = cs.get(end).map_or(text.len(), |x| x.0);
    out.push(&text[start..stop]);
    i = end;
  }
  out
}

/// The first alternative of the regex to match at `i`, as the end index it reaches.
fn next(cs: &[(usize, char)], i: usize) -> usize {
  if let Some(end) = words(cs, i) {
    return end;
  }
  if cs[i].1.is_numeric() {
    return i + 1;
  }
  if let Some(end) = punct(cs, i) {
    return end;
  }
  spaces(cs, i)
}

use super::unicode::is_mark;

/// Whether `c` has a case, by its case mappings: caseless letters (`Lm`, `Lo`) and marks are in
/// both the upper and the lower class.
fn is_cased(c: char) -> bool {
  c.to_lowercase().ne(std::iter::once(c)) || c.to_uppercase().ne(std::iter::once(c))
}

/// `\p{Ll}`: `char::is_lowercase` without the `Other_Lowercase` characters, which are `Lm`, `Lo`
/// and a few others that the regex puts in both classes. Unlike a case-mapping check, this keeps
/// lowercase letters that have no uppercase mapping (`ĸ`, `ɕ`) in the lower class only.
fn is_lowercase_letter(c: char) -> bool {
  c.is_lowercase() && !is_other_lowercase(c)
}

/// `Other_Lowercase`: the characters with the Lowercase property that are not `\p{Ll}` (mostly
/// `Lm`), so they belong to both word classes. First and last code point of each run, from
/// Python's `unicodedata` 16.0.0.
fn is_other_lowercase(c: char) -> bool {
  let runs = OTHER_LOWERCASE.as_chunks::<2>().0;
  let i = runs.partition_point(|r| r[1] < c as u32);
  runs.get(i).is_some_and(|r| r[0] <= c as u32)
}

const OTHER_LOWERCASE: &[u32] = &[
  0xAA, 0xAA, 0xBA, 0xBA, 0x2B0, 0x2B8, 0x2C0, 0x2C1, 0x2E0, 0x2E4, 0x345, 0x345, 0x37A, 0x37A,
  0x10FC, 0x10FC, 0x1D2C, 0x1D6A, 0x1D78, 0x1D78, 0x1D9B, 0x1DBF, 0x2071, 0x2071, 0x207F, 0x207F,
  0x2090, 0x209C, 0x2170, 0x217F, 0x24D0, 0x24E9, 0x2C7C, 0x2C7D, 0xA69C, 0xA69D, 0xA770, 0xA770,
  0xA7F2, 0xA7F4, 0xA7F8, 0xA7F9, 0xAB5C, 0xAB5F, 0xAB69, 0xAB69, 0x10780, 0x10780, 0x10783,
  0x10785, 0x10787, 0x107B0, 0x107B2, 0x107BA, 0x1E030, 0x1E06D,
];

/// `[\p{Lu}\p{Lt}]` among letters: `char::is_uppercase` catches `Lu` letters without a lowercase
/// mapping (such as `ℂ`), and the case-mapping check catches titlecase (`ǅ`).
fn is_upper_or_title_letter(c: char) -> bool {
  c.is_uppercase() || (is_cased(c) && c.to_lowercase().ne(std::iter::once(c)))
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`: letters that are not lowercase, and marks.
fn is_upper(c: char) -> bool {
  is_mark(c) || (is_letter(c) && !is_lowercase_letter(c))
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`: letters that are not uppercase, and marks.
fn is_lower(c: char) -> bool {
  is_mark(c) || (is_letter(c) && !is_upper_or_title_letter(c))
}

/// `[^\r\n\p{L}\p{N}]`: the optional character before a word.
fn is_prefix(c: char) -> bool {
  c != '\r' && c != '\n' && !is_letter(c) && !c.is_numeric()
}

/// The two word alternatives, with the optional prefix tried first as the regex does.
fn words(cs: &[(usize, char)], i: usize) -> Option<usize> {
  let prefix = is_prefix(cs[i].1).then_some(i + 1);
  if let Some(p) = prefix
    && let Some(end) = upper_star_lower_plus(cs, p)
  {
    return Some(end);
  }
  if let Some(end) = upper_star_lower_plus(cs, i) {
    return Some(end);
  }
  if let Some(p) = prefix
    && let Some(end) = upper_plus_lower_star(cs, p)
  {
    return Some(end);
  }
  upper_plus_lower_star(cs, i)
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`, backtracking the greedy star
/// until the plus matches at least one.
fn upper_star_lower_plus(cs: &[(usize, char)], start: usize) -> Option<usize> {
  let n = cs.len();
  let mut upper_end = start;
  while upper_end < n && is_upper(cs[upper_end].1) {
    upper_end += 1;
  }
  let mut p = upper_end;
  loop {
    if p < n && is_lower(cs[p].1) {
      let mut end = p;
      while end < n && is_lower(cs[end].1) {
        end += 1;
      }
      return Some(end);
    }
    if p == start {
      return None;
    }
    p -= 1;
  }
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`.
fn upper_plus_lower_star(cs: &[(usize, char)], start: usize) -> Option<usize> {
  let n = cs.len();
  if start >= n || !is_upper(cs[start].1) {
    return None;
  }
  let mut j = start;
  while j < n && is_upper(cs[j].1) {
    j += 1;
  }
  while j < n && is_lower(cs[j].1) {
    j += 1;
  }
  Some(j)
}

/// ` ?[^\s\p{L}\p{N}]+[\r\n/]*`: a leading space only when punctuation follows it.
fn punct(cs: &[(usize, char)], i: usize) -> Option<usize> {
  let n = cs.len();
  let mut j = if cs[i].1 == ' ' { i + 1 } else { i };
  let start = j;
  while j < n && !cs[j].1.is_whitespace() && !is_letter(cs[j].1) && !cs[j].1.is_numeric() {
    j += 1;
  }
  if j == start {
    return None;
  }
  while j < n && matches!(cs[j].1, '\r' | '\n' | '/') {
    j += 1;
  }
  Some(j)
}

/// `\s*[\r\n]+|\s+(?!\S)|\s+`: up to the last newline of a whitespace run, else the whole run at
/// the end of the text or before a lone space, else all but its last character, which goes with
/// what follows.
fn spaces(cs: &[(usize, char)], i: usize) -> usize {
  let n = cs.len();
  let mut j = i;
  let mut last_newline = None;
  while j < n && cs[j].1.is_whitespace() {
    if matches!(cs[j].1, '\r' | '\n') {
      last_newline = Some(j + 1);
    }
    j += 1;
  }
  if let Some(newline) = last_newline {
    newline
  } else if j == n || j <= i + 1 {
    j
  } else {
    j - 1
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn splits_words_at_case_changes() {
    assert_eq!(pieces("hello world"), ["hello", " world"]);
    assert_eq!(pieces("HelloWorld"), ["Hello", "World"]);
    assert_eq!(pieces("iPhone"), ["i", "Phone"]);
    assert_eq!(pieces("ABCdef"), ["ABCdef"]);
    assert_eq!(pieces("don't"), ["don", "'t"]);
  }

  #[test]
  fn splits_numbers_one_digit_at_a_time() {
    assert_eq!(pieces("12345"), ["1", "2", "3", "4", "5"]);
    assert_eq!(pieces("P3-Quattro"), ["P", "3", "-Quattro"]);
  }

  #[test]
  fn punctuation_takes_a_leading_space_and_trailing_slashes() {
    assert_eq!(pieces("hello, world!"), ["hello", ",", " world", "!"]);
    assert_eq!(pieces("a//b"), ["a", "//", "b"]);
    assert_eq!(pieces(" x"), [" x"]);
  }

  #[test]
  fn whitespace_runs_keep_their_newlines() {
    assert_eq!(pieces("a\n\nb"), ["a", "\n\n", "b"]);
    assert_eq!(pieces("hello\n  world"), ["hello", "\n", " ", " world"]);
    assert_eq!(pieces("a   b  "), ["a", "  ", " b", "  "]);
  }

  #[test]
  fn non_latin_scripts_stay_whole() {
    assert_eq!(pieces("Привет мир"), ["Привет", " мир"]);
    assert_eq!(pieces("你好，世界"), ["你好", "，世界"]);
  }

  #[test]
  fn marks_cover_every_script_and_exclude_non_marks() {
    // Mn, Mc and Me, including marks outside the common diacritic ranges.
    for c in ['\u{0301}', '\u{0e48}', '\u{093e}', '\u{20d0}', '\u{1ab0}', '\u{fe0f}'] {
      assert!(is_mark(c), "{c:?}");
    }
    // Roman numeral one is Nl: Alphabetic, but no mark. Nor are letters or spaces.
    for c in ['Ⅰ', 'a', 'ʰ', ' ', '1', 'ǅ'] {
      assert!(!is_mark(c), "{c:?}");
    }
  }

  #[test]
  fn upper_and_lower_follow_the_unicode_classes() {
    // Lm is in both classes, though it is not cased.
    assert!(is_upper('ʰ') && is_lower('ʰ'));
    // Lt is upper only, and titlecase is not lowercase.
    assert!(is_upper('ǅ') && !is_lower('ǅ'));
    // Lu without a lowercase mapping (ℂ) is upper only.
    assert!(is_upper('ℂ') && !is_lower('ℂ'));
    assert_eq!(pieces("fooℂbar"), ["foo", "ℂbar"]);
    assert!(is_upper('A') && !is_lower('A'));
    assert!(!is_upper('a') && is_lower('a'));
    // Lo and marks are in both.
    assert!(is_upper('中') && is_lower('中'));
    assert!(is_upper('\u{0e48}') && is_lower('\u{0e48}'));
    // Digits are neither.
    assert!(!is_upper('1') && !is_lower('1'));
  }

  #[test]
  fn lowercase_letters_without_an_uppercase_mapping_are_lower_only() {
    // ĸ and ɕ are Ll, but `to_uppercase` leaves them unchanged.
    assert!(!is_upper('ĸ') && is_lower('ĸ'));
    assert!(!is_upper('ɕ') && is_lower('ɕ'));
    // So an uppercase run ends before them instead of swallowing them.
    assert_eq!(pieces("ĸAa"), ["ĸ", "Aa"]);
  }

  #[test]
  fn combining_marks_stay_with_their_base() {
    assert_eq!(pieces("น่"), ["น่"]);
    assert_eq!(pieces("a\u{20d0}"), ["a\u{20d0}"]);
  }
}
