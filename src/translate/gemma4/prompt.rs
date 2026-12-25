// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::prompt::lang_name_en;
use super::super::{DecodePiece, FormattedPrompt, decode_pieces};
use super::config::Config;
use crate::error::{Result, bail};
use crate::gguf::Gguf;

/// The system message: the task, optional rules (glossary) and the fixed subtitle constraints.
pub(crate) fn system_prompt(
  source: Option<&str>,
  target: &str,
  glossary: &[(String, String)],
) -> String {
  let src = source.map(str::trim).filter(|s| !s.is_empty());
  let task = match src {
    Some(src) => {
      format!("TASK: Translate {} subtitles into {}.", lang_name_en(src), lang_name_en(target))
    }
    None => format!("TASK: Translate subtitles into {}.", lang_name_en(target)),
  };
  let mut out = task;
  let terms = glossary
    .iter()
    .map(|(a, b)| format!("{}={}", a.trim(), b.trim()))
    .collect::<Vec<_>>()
    .join("; ");
  if !terms.is_empty() {
    out.push_str(&format!("\nRULES: Terminology: {terms}."));
  }
  out.push_str(
    "\nTranslate only CURRENT_SOURCE. PREVIOUS_SOURCE and PREVIOUS_TRANSLATION are context only. \
     Preserve meaning, tone, slang, profanity, uncertainty, repetitions and incomplete speech. \
     Return only the final translation without labels or commentary.",
  );
  out
}

/// The user message: optional previous source text, then the segment to translate.
pub(crate) fn user_prompt(text: &str, context: Option<&str>) -> String {
  let ctx = context.map(str::trim).filter(|s| !s.is_empty());
  match ctx {
    Some(ctx) => format!("[PREVIOUS_SOURCE]\n{ctx}\n\n[CURRENT_SOURCE]\n{text}"),
    None => format!("[CURRENT_SOURCE]\n{text}"),
  }
}

/// The system and user messages of a Gemma 4 chat turn.
pub(crate) fn format_prompt(
  text: &str,
  source: Option<&str>,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> FormattedPrompt {
  FormattedPrompt::SystemUser {
    system: system_prompt(source, target, glossary),
    user: user_prompt(text, context),
  }
}

// ============================================================================
// Tokenizer
// ============================================================================

/// Precomputed decode action for one vocabulary entry, so decoding avoids per-token string
/// allocation and repeated `<0xXX>` hex parsing (the type is shared with Gemma 3).
fn parse_byte_token(piece: &str) -> Option<u8> {
  let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
  (hex.len() == 2).then(|| u8::from_str_radix(hex, 16).ok()).flatten()
}

pub(super) fn decode_piece(piece: &str, ty: i32) -> DecodePiece {
  if matches!(ty, 3 | 4) {
    DecodePiece::Ignore
  } else if let Some(b) = parse_byte_token(piece) {
    DecodePiece::Byte(b)
  } else {
    DecodePiece::Text(piece.replace('▁', " ").into_boxed_str())
  }
}

pub(crate) struct Tokenizer {
  pub(super) ids: std::collections::HashMap<String, u32>,
  /// `(left, right) -> (rank, merged_id)` from `tokenizer.ggml.merges`.
  pub(super) merges: std::collections::HashMap<(u32, u32), (u32, u32)>,
  /// `<0xXX>` byte-fallback token IDs.
  pub(super) byte_ids: [Option<u32>; 256],
  /// Precomputed decode action per token ID.
  pub(super) decode: Vec<DecodePiece>,
}

impl Tokenizer {
  pub fn load(g: &Gguf) -> Result<Self> {
    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let types = g.array::<i32>("tokenizer.ggml.token_type")?;
    let merges_raw = g.array::<&str>("tokenizer.ggml.merges")?;
    if types.len() != tokens.len() {
      bail!("gemma4 tokenizer: {} tokens, {} types", tokens.len(), types.len());
    }
    let mut ids = std::collections::HashMap::with_capacity(tokens.len());
    let mut byte_ids = [None; 256];
    let mut decode = Vec::with_capacity(tokens.len());
    for (i, (&t, &ty)) in tokens.iter().zip(&types).enumerate() {
      let id = i as u32;
      ids.entry(t.to_owned()).or_insert(id);
      if let Some(b) = parse_byte_token(t) {
        byte_ids[b as usize] = Some(id);
      }
      decode.push(decode_piece(t, ty));
    }
    let mut merges = std::collections::HashMap::with_capacity(merges_raw.len());
    for (rank, m) in merges_raw.iter().enumerate() {
      let Some((a, b)) = m.split_once(' ') else { continue };
      let (Some(&la), Some(&lb)) = (ids.get(a), ids.get(b)) else { continue };
      let mut joined = String::with_capacity(a.len() + b.len());
      joined.push_str(a);
      joined.push_str(b);
      if let Some(&mid) = ids.get(&joined) {
        merges.entry((la, lb)).or_insert((rank as u32, mid));
      }
    }
    Ok(Self { ids, merges, byte_ids, decode })
  }

  pub fn encode(&self, text: &str) -> Vec<u32> {
    if text.is_empty() {
      return Vec::new();
    }
    let mut seq = Vec::with_capacity(text.len());
    let mut buf = [0u8; 4];
    for ch in text.chars() {
      let ch = if ch == ' ' { '▁' } else { ch };
      let s = ch.encode_utf8(&mut buf);
      if let Some(&id) = self.ids.get(s) {
        seq.push(id);
      } else {
        for &by in s.as_bytes() {
          if let Some(id) = self.byte_ids[by as usize] {
            seq.push(id);
          }
        }
      }
    }
    while seq.len() >= 2 {
      let mut best: Option<(u32, usize, u32)> = None;
      for i in 0..seq.len() - 1 {
        if let Some(&(rank, mid)) = self.merges.get(&(seq[i], seq[i + 1]))
          && best.is_none_or(|(br, _, _)| rank < br)
        {
          best = Some((rank, i, mid));
        }
      }
      let Some((_, i, mid)) = best else { break };
      seq[i] = mid;
      seq.remove(i + 1);
    }
    seq
  }

  pub fn decode(&self, ids: &[u32]) -> String {
    decode_pieces(&self.decode, ids)
  }

  /// The chat template: `<bos><|turn>system\n…<turn|>\n<|turn>user\n…<turn|>\n<|turn>model\n`,
  /// with `prompt`'s system and user messages kept apart.
  pub fn encode_chat(&self, cfg: &Config, prompt: &FormattedPrompt) -> Vec<u32> {
    let (system, user) = match prompt {
      FormattedPrompt::Single(text) => ("", text.as_str()),
      FormattedPrompt::SystemUser { system, user } => (system.as_str(), user.as_str()),
    };
    let mut ids = Vec::with_capacity(system.len() + user.len() + 16);
    ids.push(cfg.bos);
    ids.push(cfg.turn_start);
    ids.extend(self.encode(&format!("system\n{}", system.trim())));
    ids.push(cfg.turn_end);
    ids.extend(self.encode("\n"));
    ids.push(cfg.turn_start);
    ids.extend(self.encode(&format!("user\n{}", user.trim())));
    ids.push(cfg.turn_end);
    ids.extend(self.encode("\n"));
    ids.push(cfg.turn_start);
    ids.extend(self.encode("model\n"));
    ids
  }
}

// ============================================================================
// Numeric helpers
// ============================================================================

/// The final logit softcap: `cap · tanh(x / cap)`, or `x` without one.
#[cfg(test)]
pub(crate) fn softcap(x: f32, cap: f32) -> f32 {
  if cap > 0.0 { cap * (x / cap).tanh() } else { x }
}

// ============================================================================
// CPU model
// ============================================================================
