// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::*;

pub(super) struct HunyuanTokenizer {
  tok: Tokenizer,
  merges: Merges,
  special_from: u32,
  special_below: u32,
  /// Control-token text the chat template emits, longest first, with its id (Tekken).
  special_marks: Vec<(&'static str, u32)>,
}

/// The prompt tokenizer of a loaded model: BPE for the dense families, SentencePiece unigram
/// for Gemma 3, and SentencePiece-alphabet BPE for Gemma 4.
pub(super) enum Tok {
  Dense(HunyuanTokenizer),
  Gemma3(gemma3::Tokenizer),
  Gemma4(Box<gemma4::Tokenizer>),
}

impl Tok {
  pub(super) fn load(
    g: &Gguf,
    arch: Arch,
    special_from: u32,
    special_below: u32,
    bos: Option<u32>,
    eos: u32,
  ) -> Result<Self> {
    match arch {
      Arch::Gemma3 => Ok(Tok::Gemma3(gemma3::Tokenizer::load(g)?)),
      Arch::Gemma4 => Ok(Tok::Gemma4(Box::new(gemma4::Tokenizer::load(g)?))),
      _ => Ok(Tok::Dense(HunyuanTokenizer::load(g, arch, special_from, special_below, bos, eos)?)),
    }
  }

  pub(super) fn encode(&self, arch: Arch, text: &str) -> Vec<u32> {
    match self {
      Tok::Dense(t) => t.encode(arch, text),
      Tok::Gemma3(t) => t.encode(text),
      Tok::Gemma4(t) => t.encode(text),
    }
  }

  pub(super) fn decode(&self, ids: &[u32]) -> String {
    match self {
      Tok::Dense(t) => t.decode(ids),
      Tok::Gemma3(t) => t.decode(ids),
      Tok::Gemma4(t) => t.decode(ids),
    }
  }
}

impl HunyuanTokenizer {
  pub(super) fn load(
    g: &Gguf,
    arch: Arch,
    special_from: u32,
    special_below: u32,
    bos: Option<u32>,
    eos: u32,
  ) -> Result<Self> {
    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let merges_raw = g.array::<&str>("tokenizer.ggml.merges")?;
    let tok = Tokenizer::from_tokens(&tokens)?;
    let merges = match arch {
      Arch::HunyuanDense => Merges::from_raw_partial(&tokens, &merges_raw)?,
      Arch::Qwen3 | Arch::Qwen35 | Arch::Llama => Merges::from_raw(&tokens, &merges_raw)?,
      Arch::Gemma3 | Arch::Gemma4 => unreachable!(),
    };
    // The turn tags the chat template writes are the control tokens bos and eos.
    let mut special_marks: Vec<(&'static str, u32)> = match arch {
      Arch::Llama => vec![("<s>", bos.unwrap_or(eos)), ("</s>", eos)],
      _ => Vec::new(),
    };
    special_marks.sort_by_key(|(m, _)| std::cmp::Reverse(m.len()));
    Ok(Self { tok, merges, special_from, special_below, special_marks })
  }

  pub(super) fn encode(&self, arch: Arch, text: &str) -> Vec<u32> {
    match arch {
      Arch::HunyuanDense => {
        let mut out = Vec::new();
        for piece in hunyuan_pieces(text) {
          self.merges.encode_piece(piece, &mut out);
        }
        out
      }
      Arch::Qwen3 => self.merges.encode(text),
      Arch::Qwen35 => {
        let mut out = Vec::new();
        for piece in qwen35::qwen35_pieces(text) {
          self.merges.encode_piece(piece, &mut out);
        }
        out
      }
      Arch::Gemma3 | Arch::Gemma4 => unreachable!(),
      Arch::Llama => {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some((at, mark, id)) = self
          .special_marks
          .iter()
          .filter_map(|&(m, id)| rest.find(m).map(|at| (at, m, id)))
          .min_by_key(|&(at, _, _)| at)
        {
          self.encode_tekken(&rest[..at], &mut out);
          out.push(id);
          rest = &rest[at + mark.len()..];
        }
        self.encode_tekken(rest, &mut out);
        out
      }
    }
  }

  fn encode_tekken(&self, text: &str, out: &mut Vec<u32>) {
    for piece in tekken::pieces(text) {
      self.merges.encode_piece(piece, out);
    }
  }

  pub(super) fn decode(&self, ids: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &id in ids {
      if id >= self.special_from || id < self.special_below {
        continue;
      }
      bytes.extend_from_slice(self.tok.bytes(id as usize));
    }
    String::from_utf8_lossy(&bytes).into_owned()
  }
}
