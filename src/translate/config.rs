// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::tokenizer::HunyuanTokenizer;
use super::{gemma3, gemma4, qwen35};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::qwen3::lm::Config as LmConfig;
use crate::whisper::tokenizer::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Arch {
  HunyuanDense,
  Qwen3,
  Qwen35,
  Gemma3,
  Gemma4,
  /// A plain dense Llama-family decoder with a Tekken tokenizer and no q/k head norm
  /// (Riva-Translate).
  Llama,
}

/// A formatted translation prompt: plain text, or a chat model's system and user messages kept
/// apart, so no in-band delimiter can split them.
pub(crate) enum FormattedPrompt {
  Single(String),
  SystemUser { system: String, user: String },
}

impl FormattedPrompt {
  /// The plain prompt, for templates that take one string.
  fn single(&self) -> &str {
    match self {
      Self::Single(text) => text,
      Self::SystemUser { .. } => unreachable!("a chat prompt is Gemma 4's"),
    }
  }

  pub(super) fn len(&self) -> usize {
    match self {
      Self::Single(text) => text.len(),
      Self::SystemUser { system, user } => system.len() + user.len(),
    }
  }
}

/// Special token IDs for each dense decoder family.
#[derive(Clone, Debug)]
pub(crate) enum DenseTokens {
  Hunyuan {
    bos: u32,
    user: u32,
    assistant: u32,
    eot: Option<u32>,
    end_of_sentence: Option<u32>,
    eos: u32,
  },
  Qwen3 {
    im_start: u32,
    im_end: u32,
    eot: Option<u32>,
    think: Option<(u32, u32)>,
    eos: u32,
  },
  Llama {
    bos: u32,
    eos: u32,
    /// Control tokens below this id are left out of the decoded text (Tekken keeps its control
    /// tokens at the bottom of the vocabulary).
    special_below: u32,
  },
}

/// Configuration unique to the shared dense decoder (`HunyuanDense`, `Qwen3`, `Llama`).
#[derive(Clone, Debug)]
pub(crate) struct DenseConfig {
  pub tokens: DenseTokens,
  /// Control tokens at or above this id are left out of the decoded text.
  pub special_from: u32,
}

/// Family-specific validated model configuration, the single discriminant for model dispatch.
#[derive(Clone, Debug)]
pub(crate) enum FamilyConfig {
  Dense(DenseConfig),
  Qwen35(qwen35::Config),
  Gemma3(gemma3::Config),
  Gemma4(gemma4::Config),
}

#[cfg(test)]
impl FamilyConfig {
  pub(super) fn arch(&self) -> Arch {
    match self {
      Self::Dense(d) => match d.tokens {
        DenseTokens::Hunyuan { .. } => Arch::HunyuanDense,
        DenseTokens::Qwen3 { .. } => Arch::Qwen3,
        DenseTokens::Llama { .. } => Arch::Llama,
      },
      Self::Qwen35(_) => Arch::Qwen35,
      Self::Gemma3(_) => Arch::Gemma3,
      Self::Gemma4(_) => Arch::Gemma4,
    }
  }
}

/// Validated model geometry shared by every translation family.
#[derive(Clone, Debug)]
pub(crate) struct ModelGeom {
  pub layers: usize,
  pub hidden: usize,
  pub ffn: usize,
  pub heads: usize,
  pub kv_heads: usize,
  pub head_dim: usize,
  pub rope_dim: usize,
  pub max_pos: usize,
  pub vocab_size: usize,
  pub rms_eps: f32,
  pub rope_theta: f32,
}

impl ModelGeom {
  pub(super) fn lm_config(&self, dense: &DenseConfig) -> LmConfig {
    LmConfig {
      d: self.hidden,
      heads: self.heads,
      kv_heads: self.kv_heads,
      hd: self.head_dim,
      layers: self.layers,
      d_ff: self.ffn,
      eps: self.rms_eps,
      rope_first: matches!(dense.tokens, DenseTokens::Hunyuan { .. }),
      qk_norm: !matches!(dense.tokens, DenseTokens::Llama { .. }),
    }
  }
}

#[derive(Clone, Debug)]
pub(crate) struct Config {
  pub geom: ModelGeom,
  pub family: FamilyConfig,
}

impl Config {
  #[cfg(test)]
  pub(super) fn arch(&self) -> Arch {
    self.family.arch()
  }

  pub fn load(g: &Gguf) -> Result<Self> {
    let arch_str = g.get::<&str>("general.architecture")?;
    if arch_str == "gemma3" {
      let m = gemma3::Config::load(g)?;
      return Ok(Self {
        geom: ModelGeom {
          layers: m.layers,
          hidden: m.d,
          ffn: m.d_ff,
          heads: m.heads,
          kv_heads: m.kv_heads,
          head_dim: m.hd,
          rope_dim: m.hd,
          max_pos: m.max_pos,
          vocab_size: m.vocab_size,
          rms_eps: m.rms_eps,
          rope_theta: m.rope_theta,
        },
        family: FamilyConfig::Gemma3(m),
      });
    }
    if arch_str == "qwen35" {
      let q = qwen35::Config::load(g)?;
      return Ok(Self {
        geom: ModelGeom {
          layers: q.layers,
          hidden: q.d,
          ffn: q.d_ff,
          heads: q.heads,
          kv_heads: q.kv_heads,
          head_dim: q.hd,
          rope_dim: q.rope_dim,
          max_pos: q.max_pos,
          vocab_size: q.vocab_size,
          rms_eps: q.rms_eps,
          rope_theta: q.rope_theta,
        },
        family: FamilyConfig::Qwen35(q),
      });
    }
    if arch_str == gemma4::ARCH {
      let m = gemma4::Config::load(g)?;
      return Ok(Self {
        geom: ModelGeom {
          layers: m.layers,
          hidden: m.d,
          ffn: m.d_ff,
          heads: m.heads,
          kv_heads: m.kv_heads,
          head_dim: m.hd_full.max(m.hd_swa),
          rope_dim: m.hd_full,
          max_pos: m.max_pos,
          vocab_size: m.vocab,
          rms_eps: m.rms_eps,
          rope_theta: m.rope_theta_full,
        },
        family: FamilyConfig::Gemma4(m),
      });
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DenseArch {
      HunyuanDense,
      Qwen3,
      Llama,
    }
    let (arch, prefix, expected_pre): (DenseArch, &str, &[&str]) = match arch_str {
      "hunyuan-dense" => (DenseArch::HunyuanDense, "hunyuan-dense", &["hunyuan-dense", "hunyuan"]),
      "qwen3" => (DenseArch::Qwen3, "qwen3", &["qwen2"]),
      "llama" => (DenseArch::Llama, "llama", &["tekken"]),
      other => bail!("unsupported translator architecture: {other:?}"),
    };
    g.check("tokenizer.ggml.model", &["gpt2"])?;
    g.check("tokenizer.ggml.pre", expected_pre)?;
    let key = |s: &str| format!("{prefix}.{s}");
    let u = |k: &str| Ok::<usize, crate::Error>(g.get::<u32>(&key(k))? as usize);
    let layers = u("block_count")?;
    let hidden = u("embedding_length")?;
    let ffn = u("feed_forward_length")?;
    let heads = u("attention.head_count")?;
    let kv_heads = u("attention.head_count_kv")?;
    let head_dim = u("attention.key_length")?;
    let value_dim = u("attention.value_length")?;
    if head_dim != value_dim {
      bail!("{prefix} key_length ({head_dim}) != value_length ({value_dim})");
    }
    if hidden == 0 || !hidden.is_multiple_of(32) || ffn == 0 || !ffn.is_multiple_of(32) {
      bail!("{prefix} hidden ({hidden}) and ffn ({ffn}) must be positive multiples of 32");
    }
    if layers == 0 || heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
      bail!("invalid {prefix} head geometry: {layers}L, {heads}Q, {kv_heads}KV");
    }
    if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(2) {
      bail!("unsupported {prefix} head_dim: {head_dim}");
    }
    let rms_eps = g.get::<f32>(&key("attention.layer_norm_rms_epsilon"))?;
    let rope_theta = g.get::<f32>(&key("rope.freq_base"))?;
    if !rms_eps.is_finite() || rms_eps <= 0.0 || !rope_theta.is_finite() || rope_theta <= 0.0 {
      bail!("invalid {prefix} rms_eps ({rms_eps}) or rope_theta ({rope_theta})");
    }
    if arch == DenseArch::Llama
      && let Ok(rot) = g.get::<u32>(&key("rope.dimension_count"))
      && rot as usize != head_dim
    {
      bail!("unsupported {prefix} rope.dimension_count: {rot} (head_dim {head_dim})");
    }
    if let Ok(scaling) = g.get::<&str>(&key("rope.scaling.type"))
      && scaling != "none"
    {
      bail!("unsupported {prefix} rope.scaling.type: {scaling:?}");
    }
    let max_pos = u("context_length")?;
    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let vocab_size = tokens.len();
    let eos = g.get::<u32>("tokenizer.ggml.eos_token_id")?;
    let tok = Tokenizer::from_tokens(&tokens)?;
    let find = |piece: &str| {
      tok
        .find(piece)
        .map(|id| id as u32)
        .ok_or_else(|| crate::Error::Model(format!("{prefix} vocabulary lacks {piece:?}")))
    };
    let (tokens, special_from) = match arch {
      DenseArch::HunyuanDense => {
        let bos = g.get::<u32>("tokenizer.ggml.bos_token_id")?;
        if bos as usize >= vocab_size {
          bail!("{prefix} bos token out of vocab range ({vocab_size})");
        }
        let tokens = if let Some(hy_user) = tok.find("<｜hy_User｜>").map(|id| id as u32) {
          DenseTokens::Hunyuan {
            bos,
            user: hy_user,
            assistant: find("<｜hy_Assistant｜>")?,
            eot: tok.find("<｜hy_EOT｜>").map(|id| id as u32),
            end_of_sentence: tok.find("<｜hy_end▁of▁sentence｜>").map(|id| id as u32),
            eos,
          }
        } else {
          // Hy-MT2-7B / Hy-MT3-7B template: `<|startoftext|>{prompt}<|extra_0|>`, stop `<|eos|>`.
          let start = tok.find("<|startoftext|>").map_or(bos, |id| id as u32);
          let extra0 = find("<|extra_0|>")?;
          let hy_eos = tok.find("<|eos|>").map_or(eos, |id| id as u32);
          DenseTokens::Hunyuan {
            bos: start,
            user: start,
            assistant: extra0,
            eot: tok.find("<|endoftext|>").map(|id| id as u32),
            end_of_sentence: None,
            eos: hy_eos,
          }
        };
        (tokens, 120_000)
      }
      DenseArch::Qwen3 => {
        let think = g
          .get::<&str>("tokenizer.chat_template")
          .ok()
          .filter(|t| t.contains("enable_thinking"))
          .and_then(|_| tok.find("<think>").zip(tok.find("</think>")))
          .map(|(s, e)| (s as u32, e as u32));
        let tokens = DenseTokens::Qwen3 {
          im_start: find("<|im_start|>")?,
          im_end: find("<|im_end|>")?,
          eot: tok.find("<|endoftext|>").map(|id| id as u32),
          think,
          eos,
        };
        (tokens, 151_643)
      }
      DenseArch::Llama => {
        let bos = g.get::<u32>("tokenizer.ggml.bos_token_id")?;
        if bos as usize >= vocab_size {
          bail!("{prefix} bos token out of vocab range ({vocab_size})");
        }
        // Tekken keeps its control tokens as a low contiguous range: everything below the last
        // non-normal token is a control token, and decode leaves those out.
        let types = g.array::<i32>("tokenizer.ggml.token_type")?;
        if types.len() != vocab_size {
          bail!(
            "{prefix} tokenizer.ggml.token_type has {} entries, vocabulary {vocab_size}",
            types.len()
          );
        }
        let special_below = types.iter().rposition(|&t| t != 1).map_or(0, |i| i as u32 + 1);
        if types[..special_below as usize].contains(&1) {
          bail!("{prefix} special tokens are not a low contiguous range of the vocabulary");
        }
        // Tekken's control tokens are at the bottom of the vocabulary, so none is at the top.
        (DenseTokens::Llama { bos, eos, special_below }, vocab_size as u32)
      }
    };
    let final_eos = match tokens {
      DenseTokens::Hunyuan { eos, .. }
      | DenseTokens::Qwen3 { eos, .. }
      | DenseTokens::Llama { eos, .. } => eos,
    };
    if final_eos as usize >= vocab_size {
      bail!("{prefix} eos token out of vocab range ({vocab_size})");
    }
    Ok(Self {
      geom: ModelGeom {
        layers,
        hidden,
        ffn,
        heads,
        kv_heads,
        head_dim,
        rope_dim: head_dim,
        max_pos,
        vocab_size,
        rms_eps,
        rope_theta,
      },
      family: FamilyConfig::Dense(DenseConfig { tokens, special_from }),
    })
  }
}

/// Validated family config paired with its matching tokenizer so prompt encoding matches
/// exhaustively without `unreachable!()` arms.
pub(super) enum FamilyTok {
  Dense(DenseConfig, HunyuanTokenizer),
  Qwen35(qwen35::Config, HunyuanTokenizer),
  Gemma3(gemma3::Config, gemma3::Tokenizer),
  Gemma4(gemma4::Config, Box<gemma4::Tokenizer>),
}

impl FamilyTok {
  pub(super) fn arch(&self) -> Arch {
    match self {
      Self::Dense(d, _) => match d.tokens {
        DenseTokens::Hunyuan { .. } => Arch::HunyuanDense,
        DenseTokens::Qwen3 { .. } => Arch::Qwen3,
        DenseTokens::Llama { .. } => Arch::Llama,
      },
      Self::Qwen35(..) => Arch::Qwen35,
      Self::Gemma3(..) => Arch::Gemma3,
      Self::Gemma4(..) => Arch::Gemma4,
    }
  }

  pub(super) fn is_stop(&self, id: u32) -> bool {
    match self {
      Self::Dense(d, _) => match d.tokens {
        DenseTokens::Hunyuan { eos, eot, end_of_sentence, .. } => {
          id == eos || eot == Some(id) || end_of_sentence == Some(id)
        }
        DenseTokens::Qwen3 { eos, im_end, eot, .. } => id == eos || id == im_end || eot == Some(id),
        DenseTokens::Llama { eos, .. } => id == eos,
      },
      Self::Qwen35(q, _) => q.is_stop(id),
      Self::Gemma3(m, _) => id == m.eos || id == m.end_of_turn,
      Self::Gemma4(m, _) => id == m.eos || id == m.turn_end,
    }
  }

  pub(super) fn decode(&self, ids: &[u32]) -> String {
    match self {
      Self::Dense(_, t) | Self::Qwen35(_, t) => t.decode(ids),
      Self::Gemma3(_, t) => t.decode(ids),
      Self::Gemma4(_, t) => t.decode(ids),
    }
  }

  pub(super) fn encode_prompt(&self, prompt: &FormattedPrompt) -> Vec<u32> {
    let mut ids = Vec::with_capacity(prompt.len() + 16);
    match self {
      Self::Dense(
        DenseConfig { tokens: DenseTokens::Hunyuan { bos, user, assistant, .. }, .. },
        t,
      ) => {
        ids.push(*bos);
        if *user != *bos {
          ids.push(*user);
        }
        ids.extend(t.encode(prompt.single()));
        ids.push(*assistant);
      }
      Self::Dense(
        DenseConfig { tokens: DenseTokens::Qwen3 { im_start, im_end, think, .. }, .. },
        t,
      ) => {
        ids.push(*im_start);
        ids.extend(t.encode("user\n"));
        ids.extend(t.encode(prompt.single()));
        ids.push(*im_end);
        ids.extend(t.encode("\n"));
        ids.push(*im_start);
        ids.extend(t.encode("assistant\n"));
        if let Some((ts, te)) = *think {
          ids.push(ts);
          ids.extend(t.encode("\n\n"));
          ids.push(te);
          ids.extend(t.encode("\n\n"));
        }
      }
      Self::Qwen35(q, t) => {
        ids.push(q.im_start);
        ids.extend(t.encode("user\n"));
        ids.extend(t.encode(prompt.single()));
        ids.push(q.im_end);
        ids.extend(t.encode("\n"));
        ids.push(q.im_start);
        ids.extend(t.encode("assistant\n"));
        ids.push(q.think_start);
        ids.extend(t.encode("\n\n"));
        ids.push(q.think_end);
        ids.extend(t.encode("\n\n"));
      }
      // The Gemma chat templates live in their tokenizers, and Gemma 4's reads the model config.
      Self::Gemma3(m, t) => {
        ids.extend(t.encode_chat(prompt.single(), m.bos, m.start_of_turn, m.end_of_turn));
      }
      Self::Gemma4(m, t) => ids = t.encode_chat(m, prompt),
      // The prompt already is the whole chat template, its turn tags included.
      Self::Dense(DenseConfig { tokens: DenseTokens::Llama { .. }, .. }, t) => {
        ids.extend(t.encode(prompt.single()));
      }
    }
    ids
  }
}

pub(super) fn lm_layer_name(i: usize, key: &str) -> String {
  let suffix = match key {
    "norm_attn" => "attn_norm",
    "attn.q" => "attn_q",
    "attn.k" => "attn_k",
    "attn.v" => "attn_v",
    "attn.q_norm" => "attn_q_norm",
    "attn.k_norm" => "attn_k_norm",
    "attn.o" => "attn_output",
    "norm_ffn" => "ffn_norm",
    "ffn.up" => "ffn_up",
    "ffn.gate" => "ffn_gate",
    "ffn.down" => "ffn_down",
    other => other,
  };
  format!("blk.{i}.{suffix}.weight")
}
