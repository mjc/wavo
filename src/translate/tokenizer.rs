// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::*;

/// The BPE tokenizer flavors the dense families share (`HunyuanTokenizer`); the Gemma families
/// have their own tokenizers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DenseArch {
  HunyuanDense,
  Qwen3,
  Qwen35,
  Llama,
}

impl DenseArch {
  /// The dense flavor of `arch`, or `None` for the Gemma families.
  fn of(arch: Arch) -> Option<Self> {
    match arch {
      Arch::HunyuanDense => Some(Self::HunyuanDense),
      Arch::Qwen3 => Some(Self::Qwen3),
      Arch::Qwen35 => Some(Self::Qwen35),
      Arch::Llama => Some(Self::Llama),
      Arch::Gemma3 | Arch::Gemma4 => None,
    }
  }
}

pub(super) struct HunyuanTokenizer {
  tok: Tokenizer,
  merges: Merges,
  arch: DenseArch,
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
      _ => {
        let dense = DenseArch::of(arch).expect("non-Gemma architectures use the dense tokenizer");
        Ok(Tok::Dense(HunyuanTokenizer::load(g, dense, special_from, special_below, bos, eos)?))
      }
    }
  }

  pub(super) fn encode(&self, text: &str) -> Vec<u32> {
    match self {
      Tok::Dense(t) => t.encode(text),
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
    arch: DenseArch,
    special_from: u32,
    special_below: u32,
    bos: Option<u32>,
    eos: u32,
  ) -> Result<Self> {
    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let merges_raw = g.array::<&str>("tokenizer.ggml.merges")?;
    let tok = Tokenizer::from_tokens(&tokens)?;
    let merges = match arch {
      DenseArch::HunyuanDense => Merges::from_raw_partial(&tokens, &merges_raw)?,
      DenseArch::Qwen3 | DenseArch::Qwen35 | DenseArch::Llama => {
        Merges::from_raw(&tokens, &merges_raw)?
      }
    };
    // The turn tags the chat template writes are the control tokens bos and eos.
    let mut special_marks: Vec<(&'static str, u32)> = match arch {
      DenseArch::Llama => vec![("<s>", bos.unwrap_or(eos)), ("</s>", eos)],
      _ => Vec::new(),
    };
    special_marks.sort_by_key(|(m, _)| std::cmp::Reverse(m.len()));
    Ok(Self { tok, merges, arch, special_from, special_below, special_marks })
  }

  pub(super) fn encode(&self, text: &str) -> Vec<u32> {
    match self.arch {
      DenseArch::HunyuanDense => {
        let mut out = Vec::new();
        for piece in hunyuan_pieces(text) {
          self.merges.encode_piece(piece, &mut out);
        }
        out
      }
      DenseArch::Qwen3 => self.merges.encode(text),
      DenseArch::Qwen35 => {
        let mut out = Vec::new();
        for piece in qwen35::qwen35_pieces(text) {
          self.merges.encode_piece(piece, &mut out);
        }
        out
      }
      DenseArch::Llama => {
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
