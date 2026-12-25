// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::unicode::is_mark;
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::whisper::tokenizer::is_letter;

#[derive(Clone, Debug)]
pub(crate) struct Config {
  pub layers: usize,
  pub recurrent: Vec<bool>,
  pub d: usize,
  pub d_ff: usize,
  pub heads: usize,
  pub kv_heads: usize,
  pub hd: usize,
  pub rope_dim: usize,
  pub rope_theta: f32,
  pub rms_eps: f32,
  pub max_pos: usize,
  pub vocab_size: usize,
  pub conv_k: usize,
  pub head_k_dim: usize,
  pub num_k_heads: usize,
  pub num_v_heads: usize,
  pub eos: u32,
  pub im_start: u32,
  pub im_end: u32,
  pub think_start: u32,
  pub think_end: u32,
  pub special_from: u32,
}

impl Config {
  pub fn load(g: &Gguf) -> Result<Self> {
    g.check("general.architecture", &["qwen35"])?;
    g.check("tokenizer.ggml.model", &["gpt2"])?;
    g.check("tokenizer.ggml.pre", &["qwen35"])?;

    let u = |k: &str| Ok::<usize, crate::Error>(g.get::<u32>(&format!("qwen35.{k}"))? as usize);
    let block_count = u("block_count")?;
    let nextn = g.get::<u32>("qwen35.nextn_predict_layers").unwrap_or(0) as usize;
    if block_count == 0 || nextn >= block_count {
      bail!("invalid qwen35 block_count ({block_count}) / nextn_predict_layers ({nextn})");
    }
    let layers = block_count - nextn;

    let recurrent = if let Ok(flags) = g.array::<bool>("qwen35.attention.recurrent_layers") {
      if flags.len() < layers {
        bail!("qwen35.attention.recurrent_layers has {} entries, need >= {layers}", flags.len());
      }
      flags[..layers].to_vec()
    } else {
      let interval = g.get::<u32>("qwen35.full_attention_interval").unwrap_or(4) as usize;
      if interval == 0 {
        bail!("qwen35.full_attention_interval must be positive");
      }
      (0..layers).map(|i| !(i + 1).is_multiple_of(interval)).collect()
    };

    let d = u("embedding_length")?;
    let d_ff = u("feed_forward_length")?;
    let heads = u("attention.head_count")?;
    let kv_heads = u("attention.head_count_kv")?;
    let hd = u("attention.key_length")?;
    let value_dim = u("attention.value_length")?;
    let rope_dim = u("rope.dimension_count")?;
    let max_pos = u("context_length")?;
    let rms_eps = g.get::<f32>("qwen35.attention.layer_norm_rms_epsilon")?;
    let rope_theta = g.get::<f32>("qwen35.rope.freq_base")?;

    let conv_k = u("ssm.conv_kernel")?;
    let head_k_dim = u("ssm.state_size")?;
    let num_k_heads = u("ssm.group_count")?;
    let num_v_heads = u("ssm.time_step_rank")?;
    let d_inner = u("ssm.inner_size")?;

    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let vocab_size = tokens.len();
    let eos = g.get::<u32>("tokenizer.ggml.eos_token_id")?;
    let find = |piece: &str| {
      tokens
        .iter()
        .rposition(|&t| t == piece)
        .map(|id| id as u32)
        .ok_or_else(|| crate::Error::Model(format!("qwen35 vocabulary lacks {piece:?}")))
    };
    let im_start = find("<|im_start|>")?;
    let im_end = find("<|im_end|>")?;
    let think_start = find("<think>")?;
    let think_end = find("</think>")?;
    let special_from = eos.min(im_start).min(im_end);

    let cfg = Self {
      layers,
      recurrent,
      d,
      d_ff,
      heads,
      kv_heads,
      hd,
      rope_dim,
      rope_theta,
      rms_eps,
      max_pos,
      vocab_size,
      conv_k,
      head_k_dim,
      num_k_heads,
      num_v_heads,
      eos,
      im_start,
      im_end,
      think_start,
      think_end,
      special_from,
    };
    cfg.validate(value_dim, d_inner)?;
    Ok(cfg)
  }

  pub fn validate(&self, value_dim: usize, d_inner: usize) -> Result<()> {
    if self.layers == 0 || self.recurrent.len() != self.layers {
      bail!("invalid qwen35 layer count ({})", self.layers);
    }
    if self.d == 0 || !self.d.is_multiple_of(32) || self.d_ff == 0 || !self.d_ff.is_multiple_of(32)
    {
      bail!("qwen35 hidden ({}) and ffn ({}) must be positive multiples of 32", self.d, self.d_ff);
    }
    if self.hd != value_dim {
      bail!("qwen35 key_length ({}) != value_length ({value_dim})", self.hd);
    }
    if self.heads == 0 || self.kv_heads == 0 || !self.heads.is_multiple_of(self.kv_heads) {
      bail!("invalid qwen35 attention heads: {}Q, {}KV", self.heads, self.kv_heads);
    }
    if self.hd == 0 || self.hd > 256 || !self.hd.is_multiple_of(2) {
      bail!("unsupported qwen35 head_dim: {}", self.hd);
    }
    if self.rope_dim == 0 || self.rope_dim > self.hd || !self.rope_dim.is_multiple_of(2) {
      bail!("unsupported qwen35 rope_dim: {} (hd {})", self.rope_dim, self.hd);
    }
    if !self.rms_eps.is_finite()
      || self.rms_eps <= 0.0
      || !self.rope_theta.is_finite()
      || self.rope_theta <= 0.0
    {
      bail!("invalid qwen35 rms_eps ({}) or rope_theta ({})", self.rms_eps, self.rope_theta);
    }
    if self.conv_k == 0 || self.conv_k > 16 {
      bail!("unsupported qwen35 ssm.conv_kernel: {}", self.conv_k);
    }
    if self.head_k_dim == 0
      || self.num_k_heads == 0
      || self.num_v_heads == 0
      || !self.num_v_heads.is_multiple_of(self.num_k_heads)
    {
      bail!(
        "invalid qwen35 ssm geometry: state={}, groups={}, dt_rank={}",
        self.head_k_dim,
        self.num_k_heads,
        self.num_v_heads
      );
    }
    if d_inner != self.num_v_heads * self.head_k_dim {
      bail!(
        "unsupported qwen35 ssm.inner_size ({d_inner}) != dt_rank * state_size ({})",
        self.num_v_heads * self.head_k_dim
      );
    }
    if self.eos as usize >= self.vocab_size {
      bail!("qwen35 eos token ({}) out of vocab range ({})", self.eos, self.vocab_size);
    }
    Ok(())
  }

  pub fn key_dim(&self) -> usize {
    self.num_k_heads * self.head_k_dim
  }

  pub fn val_dim(&self) -> usize {
    self.num_v_heads * self.head_k_dim
  }

  pub fn conv_dim(&self) -> usize {
    2 * self.key_dim() + self.val_dim()
  }

  pub fn qkvz_dim(&self) -> usize {
    self.conv_dim() + self.val_dim()
  }

  pub fn attn_q_dim(&self) -> usize {
    self.heads * self.hd
  }

  pub fn attn_q_total(&self) -> usize {
    self.heads * 2 * self.hd
  }

  pub fn attn_kv_dim(&self) -> usize {
    self.kv_heads * self.hd
  }

  pub fn attn_qkv_stride(&self) -> usize {
    self.attn_q_total() + 2 * self.attn_kv_dim()
  }

  pub fn is_stop(&self, id: u32) -> bool {
    id == self.eos || id == self.im_end
  }
}

/// Hand-rolled `qwen35` pre-tokenizer matching `llama.cpp`'s `LLAMA_VOCAB_PRE_TYPE_QWEN35`:
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// ```
pub(crate) fn qwen35_pieces(text: &str) -> Vec<&str> {
  let c: Vec<(usize, char)> = text.char_indices().collect();
  let at = |i: usize| c.get(i).map(|x| x.1);
  let lm = |i: usize| at(i).is_some_and(|ch| is_letter(ch) || is_mark(ch));
  let other = |x: char| !x.is_whitespace() && !is_letter(x) && !is_mark(x) && !x.is_numeric();
  let newline = |x: char| x == '\r' || x == '\n';
  let mut out = Vec::new();
  let mut i = 0;
  while i < c.len() {
    let x = c[i].1;
    let lower = |j: usize| at(j).map(|x| x.to_ascii_lowercase());
    let end = match x {
      '\'' if matches!(lower(i + 1), Some('s' | 't' | 'm' | 'd')) => i + 2,
      '\''
        if matches!(
          (lower(i + 1), lower(i + 2)),
          (Some('r' | 'v'), Some('e')) | (Some('l'), Some('l'))
        ) =>
      {
        i + 3
      }
      _ if lm(i) || (!newline(x) && !is_letter(x) && !x.is_numeric() && lm(i + 1)) => {
        let mut j = if lm(i) { i + 1 } else { i + 2 };
        while lm(j) {
          j += 1;
        }
        j
      }
      _ if x.is_numeric() => i + 1,
      _ if other(x) || (x == ' ' && at(i + 1).is_some_and(other)) => {
        let mut j = i + 1;
        while at(j).is_some_and(other) {
          j += 1;
        }
        while at(j).is_some_and(newline) {
          j += 1;
        }
        j
      }
      _ => {
        let mut j = i;
        while at(j).is_some_and(char::is_whitespace) {
          j += 1;
        }
        match (i..j).rev().find(|&k| newline(c[k].1)) {
          Some(k) => k + 1,
          None if j == c.len() || j - i == 1 => j,
          None => j - 1,
        }
      }
    };
    let to = c.get(end).map_or(text.len(), |x| x.0);
    out.push(&text[c[i].0..to]);
    i = end;
  }
  out
}
