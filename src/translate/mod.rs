// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Offline text-to-text translation on local GGUF models (`Hy-MT3-1.8B` / `Hy-MT2-1.8B`,
//! `Qwen3`, `Index-Translate-2B` / `qwen35` hybrid Gated DeltaNet + gated full attention, and
//! `TranslateGemma-4B` / `gemma3` with alternating sliding-window and global attention).

pub(crate) mod gemma3;
pub(crate) mod gemma4;
#[cfg(test)]
mod goldens;
pub(crate) mod lanes;
pub(crate) mod prefix;
pub(crate) mod qwen35;
pub(crate) mod tekken;
pub(crate) mod unicode;

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::Device;
use crate::ane::{Backend as DeviceBackend, ComputeTarget, Target};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Gpu, Groups, Pass};
use crate::lanes::{
  ActiveLane, BatchPlan, LaneMask, LaneScheduler, SpeculativeLoop, drive_speculative,
};
use crate::qwen3::cpu::Lm as CpuLm;
use crate::qwen3::lm::{Buffers as GpuBuffers, Config as LmConfig, Lm as GpuLm};
use crate::transformer::rope_table;
use crate::whisper::tokenizer::{Merges, Tokenizer};

const MAX_CTX: usize = 2048;
const DEFAULT_MAX_TOKENS: usize = 256;
/// Decoder steps in one GPU pass, each reading the token chosen by the one before it.
const AHEAD: usize = 8;

/// Options for [`Translator::translate_with`].
///
/// Start from [`TranslateOptions::new`] or `TranslateOptions::default()` (`target: "en"`,
/// `max_tokens: 256`) and set fields to override.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TranslateOptions {
  /// Optional source language code (ISO 639-1, such as `"ru"`, `"es"`, or `"ja"`).
  pub source: Option<String>,
  /// Target language code (ISO 639-1, such as `"en"`, `"ru"`, or `"es"`).
  pub target: String,
  /// Optional prior dialogue context used only for disambiguation (never translated).
  pub context: Option<String>,
  /// Optional terminology glossary entries as `(source, target)` pairs.
  pub glossary: Vec<(String, String)>,
  /// Maximum number of generated tokens; `0` uses the default (`256`).
  pub max_tokens: usize,
}

impl Default for TranslateOptions {
  fn default() -> Self {
    Self {
      source: None,
      target: "en".into(),
      context: None,
      glossary: Vec::new(),
      max_tokens: DEFAULT_MAX_TOKENS,
    }
  }
}

impl TranslateOptions {
  /// Creates options targeting `target` (an ISO 639-1 code such as `"en"` or `"ru"`).
  pub fn new(target: impl Into<String>) -> Self {
    Self { target: target.into(), ..Self::default() }
  }

  /// Sets the optional source language code.
  #[must_use]
  pub fn source(mut self, source: impl Into<String>) -> Self {
    self.source = Some(source.into());
    self
  }

  /// Sets optional prior dialogue context used to disambiguate the segment.
  #[must_use]
  pub fn context(mut self, context: impl Into<String>) -> Self {
    self.context = Some(context.into());
    self
  }

  /// Sets terminology glossary entries as `(source, target)` pairs.
  #[must_use]
  pub fn glossary(mut self, glossary: Vec<(String, String)>) -> Self {
    self.glossary = glossary;
    self
  }

  /// Sets the maximum number of generated tokens (`0` uses `256`).
  #[must_use]
  pub fn max_tokens(mut self, max_tokens: usize) -> Self {
    self.max_tokens = max_tokens;
    self
  }
}

/// An offline text-to-text translation model loaded on the GPU or CPU.
///
/// Supports `Index-Translate-2B` (`qwen35`), `Hy-MT3-1.8B` (`hunyuan-dense`),
/// `Qwen3-4B-Instruct-2507` (`qwen3`), `TranslateGemma-4B` (`gemma3`), Gemma 4 (`gemma4`) and
/// `Riva-Translate` (`llama`) GGUF models with F32, F16, Q8_0, Q4/Q5 or K-quant weights. Load once
/// with [`Translator::load`] or [`Translator::load_with`], then call [`Translator::translate`] or
/// [`Translator::translate_with`]. `Translator` is `Send` and `Sync`.
pub struct Translator(Engine);

impl Translator {
  /// Loads a translation GGUF model on [`crate::Backend::Auto`] (GPU when a hardware GPU is
  /// available, else CPU).
  ///
  /// # Errors
  ///
  /// - [`crate::Error::Io`]: the file can't be read.
  /// - [`crate::Error::Model`]: not a valid `qwen35`, `hunyuan-dense`, or `qwen3` GGUF, or
  ///   missing/unsupported metadata or tensors.
  /// - [`crate::Error::Adapter`], [`crate::Error::Device`]: GPU initialization failed.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let tr = wavo::Translator::load("Index-Translate-2B.Q8_0.gguf")?;
  /// println!("{}", tr.translate("Привет, мир!", "en")?);
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    Self::load_with(path, crate::Backend::Auto)
  }

  /// Loads a translation GGUF model on the specified [`crate::Backend`].
  ///
  /// # Errors
  ///
  /// Same as [`Translator::load`]; [`crate::Error::Model`] for
  /// [`crate::Backend::NeuralEngine`], which translation models do not use;
  /// [`crate::Error::Gpu`] for an out-of-range [`crate::Backend::GpuAt`] index.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// let tr = wavo::Translator::load_with("Index-Translate-2B.Q8_0.gguf", wavo::Backend::Cpu)?;
  /// # Ok::<(), wavo::Error>(())
  /// ```
  pub fn load_with(path: impl AsRef<Path>, backend: crate::Backend) -> Result<Self> {
    let g = Gguf::open(path.as_ref())?;
    let target = ComputeTarget::resolve(backend, "translation models run")?;
    Ok(Self(Engine::load(&g, target.into())?))
  }

  /// The GPU or CPU device the model runs on.
  pub fn device(&self) -> &Device {
    self.0.device()
  }

  /// Translates `text` into `target` (an ISO 639-1 code such as `"en"`, `"ru"`, or `"es"`)
  /// using default options. Empty or whitespace-only input returns an empty string.
  ///
  /// # Errors
  ///
  /// Returns [`crate::Error::Model`] if `target` is empty or the prompt exceeds the context
  /// limit, or a GPU error if GPU execution fails.
  pub fn translate(&self, text: &str, target: &str) -> Result<String> {
    self.translate_with(text, &TranslateOptions::new(target))
  }

  /// Translates `text` using `options` (source hint, prior context, terminology glossary, and
  /// token budget). Empty or whitespace-only input returns an empty string.
  ///
  /// # Errors
  ///
  /// Returns [`crate::Error::Model`] if `options.target` is empty or the prompt exceeds the
  /// context limit, or a GPU error if GPU execution fails.
  pub fn translate_with(&self, text: &str, options: &TranslateOptions) -> Result<String> {
    if text.trim().is_empty() {
      return Ok(String::new());
    }
    let opts = ValidatedOptions::try_from(options)?;
    let prompt = self.format_prompt_for(text, &opts);
    self.0.translate_formatted_for(opts.source, opts.target, &prompt, opts.max_new)
  }

  /// Translates `texts` into `target` (an ISO 639-1 code such as `"en"`, `"ru"`, or `"es"`)
  /// using default options, batching independent prompts on the GPU when the loaded model
  /// supports it. Output order matches `texts`; empty or whitespace-only entries yield empty
  /// strings.
  ///
  /// # Errors
  ///
  /// Returns [`crate::Error::Model`] if `target` is empty or any prompt exceeds the context
  /// limit, or a GPU error if GPU execution fails.
  pub fn translate_batch(&self, texts: &[&str], target: &str) -> Result<Vec<String>> {
    self.translate_batch_with(texts, &TranslateOptions::new(target))
  }

  /// Translates `texts` using shared `options`, batching independent prompts on the GPU when the
  /// loaded model supports it. Output order matches `texts`; empty or whitespace-only entries
  /// yield empty strings.
  ///
  /// # Errors
  ///
  /// Returns [`crate::Error::Model`] if `options.target` is empty or any prompt exceeds the
  /// context limit, or a GPU error if GPU execution fails.
  pub fn translate_batch_with(
    &self,
    texts: &[&str],
    options: &TranslateOptions,
  ) -> Result<Vec<String>> {
    self.translate_batch_iter(texts.iter().map(|&text| (text, options)))
  }

  /// Translates `(text, options)` items together, batching independent prompts on the GPU when the
  /// loaded model supports it (length-sorted inside the engine). Output order matches `items`;
  /// empty or whitespace-only entries yield empty strings.
  ///
  /// # Errors
  ///
  /// Returns [`crate::Error::Model`] if any non-empty item has an empty `options.target` or
  /// exceeds the context limit, or a GPU error if GPU execution fails.
  pub fn translate_batch_options(
    &self,
    items: &[(&str, &TranslateOptions)],
  ) -> Result<Vec<String>> {
    self.translate_batch_iter(items.iter().copied())
  }

  fn translate_batch_iter<'a>(
    &self,
    items: impl ExactSizeIterator<Item = (&'a str, &'a TranslateOptions)>,
  ) -> Result<Vec<String>> {
    let len = items.len();
    if len == 0 {
      return Ok(Vec::new());
    }
    let mut out = vec![String::new(); len];
    let mut slots = Vec::with_capacity(len);
    let mut prompts = Vec::with_capacity(len);
    let mut caps = Vec::with_capacity(len);
    for (i, (text, options)) in items.enumerate() {
      if text.trim().is_empty() {
        continue;
      }
      let opts = ValidatedOptions::try_from(options)?;
      slots.push(i);
      caps.push(cue_max_new(text, opts.max_new));
      prompts.push(self.format_prompt_for(text, &opts));
    }
    if prompts.is_empty() {
      return Ok(out);
    }
    let pairs: Vec<(&FormattedPrompt, usize)> = prompts.iter().zip(caps).collect();
    let translated = self.0.translate_batch_prompts_capped(&pairs)?;
    for (slot, text) in slots.into_iter().zip(translated) {
      out[slot] = text;
    }
    Ok(out)
  }

  fn format_prompt_for(&self, text: &str, opts: &ValidatedOptions<'_>) -> FormattedPrompt {
    let prompt = match self.0.family.arch() {
      Arch::Qwen35 => {
        format_inst_trans(text, opts.source, opts.target, opts.context, opts.glossary)
      }
      Arch::Gemma4 => {
        return gemma4::format_prompt(text, opts.source, opts.target, opts.context, opts.glossary);
      }
      Arch::HunyuanDense | Arch::Qwen3 | Arch::Gemma3 => format_prompt_with(
        text,
        opts.source.unwrap_or(""),
        opts.target,
        opts.context,
        opts.glossary,
      ),
      Arch::Llama => format_riva(text, opts.source, opts.target, opts.context, opts.glossary),
    };
    FormattedPrompt::Single(prompt)
  }
}

struct ValidatedOptions<'a> {
  source: Option<&'a str>,
  target: &'a str,
  context: Option<&'a str>,
  glossary: &'a [(String, String)],
  max_new: usize,
}

impl<'a> TryFrom<&'a TranslateOptions> for ValidatedOptions<'a> {
  type Error = crate::Error;

  fn try_from(options: &'a TranslateOptions) -> Result<Self> {
    let target = options.target.trim();
    if target.is_empty() {
      bail!("translation target language must not be empty");
    }
    Ok(Self {
      source: options.source.as_deref(),
      target,
      context: options.context.as_deref(),
      glossary: &options.glossary,
      max_new: if options.max_tokens == 0 { DEFAULT_MAX_TOKENS } else { options.max_tokens },
    })
  }
}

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

  fn len(&self) -> usize {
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
  fn lm_config(&self, dense: &DenseConfig) -> LmConfig {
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
enum FamilyTok {
  Dense(DenseConfig, HunyuanTokenizer),
  Qwen35(qwen35::Config, HunyuanTokenizer),
  Gemma3(gemma3::Config, gemma3::Tokenizer),
  Gemma4(gemma4::Config, Box<gemma4::Tokenizer>),
}

impl FamilyTok {
  fn arch(&self) -> Arch {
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

  fn is_stop(&self, id: u32) -> bool {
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

  fn decode(&self, ids: &[u32]) -> String {
    match self {
      Self::Dense(_, t) | Self::Qwen35(_, t) => t.decode(ids),
      Self::Gemma3(_, t) => t.decode(ids),
      Self::Gemma4(_, t) => t.decode(ids),
    }
  }

  fn encode_prompt(&self, prompt: &FormattedPrompt) -> Vec<u32> {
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

fn lm_layer_name(i: usize, key: &str) -> String {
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

fn is_cjk(c: char) -> bool {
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

fn is_unicode_punct(c: char) -> bool {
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

use unicode::is_mark;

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
fn split_word_punct_ws<'a>(text: &'a str, out: &mut Vec<&'a str>) {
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

mod tokenizer;
use tokenizer::*;

fn lang_name_en(code: &str) -> &str {
  match code {
    "en" => "English",
    "ru" => "Russian",
    "zh" => "Chinese",
    "ja" => "Japanese",
    "ko" => "Korean",
    "de" => "German",
    "fr" => "French",
    "es" => "Spanish",
    "nl" => "Dutch",
    "pt" => "Portuguese",
    "it" => "Italian",
    "he" => "Hebrew",
    "ar" => "Arabic",
    "uk" => "Ukrainian",
    "pl" => "Polish",
    "tr" => "Turkish",
    "vi" => "Vietnamese",
    "th" => "Thai",
    "id" => "Indonesian",
    "hi" => "Hindi",
    "fa" => "Persian",
    other => other,
  }
}

fn lang_name_zh(code: &str) -> &str {
  match code {
    "en" => "英语",
    "ru" => "俄语",
    "zh" => "中文",
    "ja" => "日语",
    "ko" => "韩语",
    "de" => "德语",
    "fr" => "法语",
    "es" => "西班牙语",
    "pt" => "葡萄牙语",
    "it" => "意大利语",
    "he" => "希伯来语",
    "ar" => "阿拉伯语",
    "uk" => "乌克兰语",
    other => other,
  }
}

/// Formats Tencent's official Hy-MT3 translation prompt (English template for non-ZH pairs,
/// Chinese template when either language is Chinese).
pub(crate) fn format_prompt(
  text: &str,
  source: &str,
  target: &str,
  context: Option<&str>,
) -> String {
  let uses_zh = source == "zh" || target == "zh";
  match (uses_zh, context.filter(|c| !c.trim().is_empty())) {
    (true, Some(ctx)) => format!(
      "{ctx}\n参考上面的信息，把下面的文本翻译为{}，注意不需要翻译上文，也不要额外解释：\n{text}",
      lang_name_zh(target)
    ),
    (true, None) => {
      format!(
        "将以下文本翻译为{}，注意只需要输出翻译后的结果，不要额外解释：\n{text}",
        lang_name_zh(target)
      )
    }
    (false, Some(ctx)) => format!(
      "{ctx}\nBased on the context above, translate only the following segment into {}, without additional explanation.\n{text}",
      lang_name_en(target)
    ),
    (false, None) => format!(
      "Translate the following segment into {}, without additional explanation.\n{text}",
      lang_name_en(target)
    ),
  }
}

/// Formats a Hy-MT3 / Qwen3 prompt with an optional terminology glossary.
pub(crate) fn format_prompt_with(
  text: &str,
  source: &str,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  let uses_zh = source == "zh" || target == "zh";
  let ctx = context.map(str::trim).filter(|c| !c.is_empty());
  let mut out = format_prompt(text, source, target, ctx);
  if !glossary.is_empty() {
    let list = glossary
      .iter()
      .map(|(k, v)| format!("{} -> {}", k.trim(), v.trim()))
      .collect::<Vec<_>>()
      .join("\n");
    if uses_zh {
      out = format!("参考下面的术语表（不要额外解释）：\n{list}\n\n{out}");
    } else {
      out =
        format!("Use the following glossary (without additional explanation):\n{list}\n\n{out}");
    }
  }
  out
}

/// Formats an Index-Translate-2B prompt, upgrading to its `instTrans` constraint template when
/// prior context or terminology glossary entries are supplied.
pub(crate) fn format_inst_trans(
  text: &str,
  source: Option<&str>,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  let ctx = context.map(str::trim).filter(|s| !s.is_empty());
  if ctx.is_none() && glossary.is_empty() {
    return format!(
      "Translate the following segment into {}, without additional explanation.\n{text}",
      lang_name_en(target)
    );
  }
  let src_label = source
    .map(str::trim)
    .filter(|s| !s.is_empty())
    .map(|s| format!("{} ", lang_name_en(s)))
    .unwrap_or_default();
  let mut out = format!(
    "Please translate the following {src_label}subtitle into {} and strictly follow all constraints.\n\
     【Source Text】\n{text}\n\n【Constraints】\n",
    lang_name_en(target)
  );
  let mut n = 1;
  if let Some(ctx) = ctx {
    out.push_str(&format!(
      "{n}. 【Context】Prior dialogue (for disambiguation only, do not translate):\n{ctx}\n"
    ));
    n += 1;
  }
  if !glossary.is_empty() {
    let terms = glossary
      .iter()
      .map(|(k, v)| format!("{}→{}", k.trim(), v.trim()))
      .collect::<Vec<_>>()
      .join(", ");
    out.push_str(&format!("{n}. 【Hard Constraints】Terminology glossary: {terms}.\n"));
  }
  out.push_str("Output the translation directly, without any extra explanation.");
  out
}

/// The English name Riva-Translate's chat template gives a language code (its `language_pairs`
/// table): the regional variants the model lists keep their own names.
fn riva_lang_name(code: &str) -> &str {
  match code {
    "en" => "English",
    "cs" => "Czech",
    "da" => "Danish",
    "de" => "German",
    "el" => "Greek",
    "es" | "es-es" => "European Spanish",
    "es-us" => "Latin American Spanish",
    "fi" => "Finnish",
    "fr" => "French",
    "hu" => "Hungarian",
    "it" => "Italian",
    "lt" => "Lithuanian",
    "lv" => "Latvian",
    "nl" => "Dutch",
    "no" => "Norwegian",
    "pl" => "Polish",
    "pt" | "pt-pt" => "European Portuguese",
    "pt-br" => "Brazilian Portuguese",
    "ro" => "Romanian",
    "ru" => "Russian",
    "sk" => "Slovak",
    "sv" => "Swedish",
    "zh" | "zh-cn" => "Simplified Chinese",
    "zh-tw" => "Traditional Chinese",
    "ja" => "Japanese",
    "hi" => "Hindi",
    "ko" => "Korean",
    "et" => "Estonian",
    "sl" => "Slovenian",
    "bg" => "Bulgarian",
    "uk" => "Ukrainian",
    "hr" => "Croatian",
    "ar" => "Arabic",
    "vi" => "Vietnamese",
    "tr" => "Turkish",
    "id" => "Indonesian",
    "th" => "Thai",
    other => other,
  }
}

/// Riva-Translate's official chat prompt: a `System` turn naming the language pair (the model's
/// `language_pairs` template, e.g. `ru-en` is Russian to English), a `User` turn with the text,
/// and the `Assistant` turn to generate. Each turn is wrapped in `<s>`/`</s>` control tags.
/// Breaks literal `<s>` / `</s>` control tags in untrusted Riva prompt fields so the Tekken
/// encoder cannot promote them into BOS/EOS tokens.
fn escape_riva_tags(text: &str) -> std::borrow::Cow<'_, str> {
  if !text.contains("<s>") && !text.contains("</s>") {
    return std::borrow::Cow::Borrowed(text);
  }
  std::borrow::Cow::Owned(text.replace("</s>", "</ s>").replace("<s>", "< s>"))
}

pub(crate) fn format_riva(
  text: &str,
  source: Option<&str>,
  target: &str,
  context: Option<&str>,
  glossary: &[(String, String)],
) -> String {
  let target = target.trim();
  let mut system = match (source.map(str::trim).filter(|s| !s.is_empty()), target) {
    (Some(source), target) if !target.is_empty() => Some(format!(
      "You are an expert at translating text from {} to {}.",
      riva_lang_name(source),
      riva_lang_name(target)
    )),
    (None, target) if !target.is_empty() => {
      Some(format!("You are an expert at translating text to {}.", riva_lang_name(target)))
    }
    _ => None,
  };
  if !glossary.is_empty() {
    let terms = glossary
      .iter()
      .map(|(k, v)| format!("{} -> {}", escape_riva_tags(k.trim()), escape_riva_tags(v.trim())))
      .collect::<Vec<_>>()
      .join("; ");
    system
      .get_or_insert_with(String::new)
      .push_str(&format!("\nTerminology (use these translations): {terms}."));
  }
  let mut user = String::new();
  if let Some(ctx) = context.map(str::trim).filter(|c| !c.is_empty()) {
    user.push_str("Context:\n");
    user.push_str(&escape_riva_tags(ctx));
    user.push_str("\n\n");
  }
  user.push_str(&escape_riva_tags(text.trim()));
  let mut out = String::new();
  if let Some(system) = system.filter(|s| !s.is_empty()) {
    out.push_str("<s>System\n");
    out.push_str(&system);
    out.push_str("</s>\n");
  }
  out.push_str("<s>User\n");
  out.push_str(&user);
  out.push_str("</s>\n<s>Assistant\n");
  out
}

/// Single-lane greedy decode: takes the first generated token `first`, then repeatedly calls
/// `step(token, pos)` until `is_stop(token)` or `max_new` tokens are collected.
pub(super) fn greedy(
  first: u32,
  prefill: usize,
  max_new: usize,
  is_stop: impl Fn(u32) -> bool,
  mut step: impl FnMut(u32, usize) -> u32,
) -> Vec<u32> {
  let mut out = Vec::new();
  let mut next = first;
  for step_idx in 0..max_new {
    if is_stop(next) {
      break;
    }
    out.push(next);
    if step_idx + 1 == max_new {
      break;
    }
    next = step(next, prefill + step_idx);
  }
  out
}

enum OnGpu {
  Dense {
    lm: Box<GpuLm>,
    rope: Vec<f32>,
    prefix: Mutex<PrefixSlot<GpuBuffers>>,
  },
  Qwen35 {
    lm: Box<qwen35::GpuModel>,
    rope: Vec<f32>,
  },
  Gemma3 {
    lm: Box<gemma3::GpuModel>,
    rope: Vec<f32>,
    prefix: Mutex<PrefixSlot<gemma3::GpuBuffers>>,
  },
  Gemma4 {
    lm: Box<gemma4::GpuModel>,
    prefix: Mutex<PrefixSlot<()>>,
  },
}

enum OnCpu {
  Dense { lm: CpuLm, rope: Vec<f32>, prefix: Box<Mutex<PrefixSlot<crate::qwen3::cpu::Cache>>> },
  Qwen35 { lm: qwen35::CpuModel, rope: Vec<f32> },
  Gemma3 { lm: Box<gemma3::CpuModel>, rope: Vec<f32> },
  Gemma4(gemma4::CpuModel),
}

struct RunIo {
  cap: usize,
  id_buf: Buffer,
  read_buf: Buffer,
}

/// Reusable prompt token buffer, readback buffer, and host staging slice for `run_gpu`.
#[derive(Default)]
struct RunIoSlot {
  bufs: Option<RunIo>,
  bits: Vec<f32>,
}

impl RunIoSlot {
  fn prepare(&mut self, gpu: &Gpu, prompt: &[u32], cap: usize) -> (&Buffer, &Buffer) {
    let io = match self.bufs.take() {
      Some(io) if io.cap >= cap => io,
      _ => {
        let fit = cap.next_multiple_of(64);
        RunIo { cap: fit, id_buf: gpu.buffer(fit), read_buf: gpu.readback(fit) }
      }
    };
    let io = self.bufs.insert(io);
    self.bits.clear();
    self.bits.extend(prompt.iter().map(|&id| f32::from_bits(id)));
    self.bits.resize(cap, 0.0);
    gpu.write(&io.id_buf, &self.bits);
    (&io.id_buf, &io.read_buf)
  }
}

/// Prefix KV reuse state paired with its own reusable buffer type and run I/O scratch, kept behind
/// a mutex so `Translator` stays `Sync` and the session and KV cache are always locked together.
struct PrefixSlot<B> {
  session: prefix::SessionPrefix,
  bufs: Option<B>,
  io: RunIoSlot,
}

impl<B> PrefixSlot<B> {
  fn new(budget: prefix::KvBudget) -> Self {
    Self { session: prefix::SessionPrefix::new(budget), bufs: None, io: RunIoSlot::default() }
  }
}

/// Holds a [`PrefixSlot`] lock for one translation run.
///
/// Clears the session on drop unless [`Self::commit`] succeeded with a prefix key, so early
/// returns, errors, keyless runs, and panics can never leave stale KV validity metadata behind.
struct PrefixRun<'a, B> {
  slot: MutexGuard<'a, PrefixSlot<B>>,
  key: Option<&'a prefix::PrefixKey>,
  prompt: &'a [u32],
  committed: bool,
}

impl<'a, B> PrefixRun<'a, B> {
  fn begin(
    slot: &'a Mutex<PrefixSlot<B>>,
    key: Option<&'a prefix::PrefixKey>,
    prompt: &'a [u32],
  ) -> Self {
    let guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    Self { slot: guard, key, prompt, committed: false }
  }

  /// Maximum reusable prefix length, clamped to exclude the final prompt token whose logits depend
  /// on its own input token.
  fn plan(&self, last_slot: usize) -> usize {
    match self.key {
      Some(k) => self.slot.session.plan(k, self.prompt).prefill_from.min(last_slot),
      None => 0,
    }
  }

  /// Takes the cached buffer if `fits` accepts it at the planned reuse length, else builds a fresh
  /// one and resets reuse to `0`. Always rolls the session back to the retained prefix.
  fn take_or_build(
    &mut self,
    last_slot: usize,
    fits: impl FnOnce(&B, usize) -> bool,
    build: impl FnOnce() -> B,
  ) -> (usize, B) {
    let mut reuse = self.plan(last_slot);
    let bufs = match self.slot.bufs.take() {
      Some(b) if fits(&b, reuse) => b,
      _ => {
        reuse = 0;
        build()
      }
    };
    self.slot.session.rollback(reuse);
    (reuse, bufs)
  }

  fn rollback(&mut self, reuse: usize) {
    self.slot.session.rollback(reuse);
  }

  fn restore(&mut self, bufs: B) {
    self.slot.bufs = Some(bufs);
  }

  /// Marks the full prompt prefix valid when this run has a prefix key; keyless runs clear on drop.
  fn commit(mut self) {
    if let Some(k) = self.key {
      self.slot.session.commit(k.clone(), self.prompt);
      self.committed = true;
    }
  }
}

impl<B> Drop for PrefixRun<'_, B> {
  fn drop(&mut self) {
    if !self.committed {
      self.slot.session.clear();
    }
  }
}

pub(crate) struct Engine {
  geom: ModelGeom,
  family: FamilyTok,
  backend: DeviceBackend<OnGpu, OnCpu>,
}

impl Engine {
  pub fn load(g: &Gguf, target: Target) -> Result<Self> {
    let cfg = Config::load(g)?;
    let max_ctx = cfg.geom.max_pos.min(MAX_CTX);
    let make_rope = || rope_table(cfg.geom.rope_theta, cfg.geom.rope_dim, max_ctx);
    // The KV cache is F16 on both the GPU and the CPU, so `element_bytes` is 2.
    let budget = prefix::KvBudget {
      layers: cfg.geom.layers,
      max_tokens: max_ctx,
      kv_heads: cfg.geom.kv_heads,
      head_dim: cfg.geom.head_dim,
      element_bytes: 2,
    };
    let (tok_res, backend) = std::thread::scope(|s| {
      let tok = s.spawn(|| Tok::load(g, &cfg.family));
      let backend = DeviceBackend::new(
        target,
        |gpu| match &cfg.family {
          FamilyConfig::Gemma4(mcfg) => Ok(OnGpu::Gemma4 {
            lm: Box::new(gemma4::GpuModel::load(gpu, g, mcfg.clone())?),
            prefix: Mutex::new(PrefixSlot::new(budget)),
          }),
          FamilyConfig::Gemma3(mcfg) => Ok(OnGpu::Gemma3 {
            lm: Box::new(gemma3::GpuModel::load(gpu, g, mcfg.clone())?),
            rope: make_rope(),
            prefix: Mutex::new(PrefixSlot::new(budget)),
          }),
          FamilyConfig::Qwen35(qcfg) => Ok(OnGpu::Qwen35 {
            lm: Box::new(qwen35::GpuModel::load(gpu, g, qcfg.clone())?),
            rope: make_rope(),
          }),
          FamilyConfig::Dense(dcfg) => Ok(OnGpu::Dense {
            lm: Box::new(GpuLm::load_with_head(
              gpu,
              g,
              cfg.geom.lm_config(dcfg),
              cfg.geom.vocab_size,
              "token_embd.weight",
              Some("output.weight"),
              "output_norm.weight",
              lm_layer_name,
            )?),
            rope: make_rope(),
            prefix: Mutex::new(PrefixSlot::new(budget)),
          }),
        },
        || match &cfg.family {
          FamilyConfig::Gemma4(mcfg) => Ok(OnCpu::Gemma4(gemma4::CpuModel::load(g, mcfg.clone())?)),
          FamilyConfig::Gemma3(mcfg) => Ok(OnCpu::Gemma3 {
            lm: Box::new(gemma3::CpuModel::load(g, mcfg.clone())?),
            rope: make_rope(),
          }),
          FamilyConfig::Qwen35(qcfg) => {
            Ok(OnCpu::Qwen35 { lm: qwen35::CpuModel::load(g, qcfg.clone())?, rope: make_rope() })
          }
          FamilyConfig::Dense(dcfg) => Ok(OnCpu::Dense {
            lm: CpuLm::load_with(
              g,
              cfg.geom.lm_config(dcfg),
              cfg.geom.vocab_size,
              "token_embd.weight",
              "output_norm.weight",
              lm_layer_name,
            )?,
            rope: make_rope(),
            prefix: Box::new(Mutex::new(PrefixSlot::new(budget))),
          }),
        },
      );
      (tok.join().unwrap(), backend)
    });
    let family = tok_res?.into_family(cfg.family)?;
    Ok(Self { geom: cfg.geom, family, backend: backend? })
  }

  pub fn device(&self) -> &Device {
    self.backend.device()
  }

  /// The identity of the KV prefix a translation may share with the previous one. A `client_scope`
  /// of `0` disables reuse (see [`prefix::SessionPrefix::plan`]).
  pub(crate) fn prefix_key(
    &self,
    source_lang: Option<&str>,
    target_lang: &str,
    client_scope: u64,
  ) -> prefix::PrefixKey {
    prefix_key_for(
      &self.geom,
      self.family.arch(),
      self.device(),
      source_lang,
      target_lang,
      client_scope,
    )
  }

  #[cfg(test)]
  pub fn translate(
    &self,
    text: &str,
    source: &str,
    target: &str,
    context: Option<&str>,
    max_new: usize,
  ) -> Result<String> {
    if text.trim().is_empty() {
      return Ok(String::new());
    }
    let prompt = format_prompt(text, source, target, context);
    self.translate_formatted_for(Some(source), target, &FormattedPrompt::Single(prompt), max_new)
  }

  #[cfg(test)]
  pub fn translate_prompt(&self, prompt: &str, max_new: usize) -> Result<String> {
    self.translate_formatted(&FormattedPrompt::Single(prompt.to_owned()), max_new)
  }

  fn translate_formatted(&self, prompt: &FormattedPrompt, max_new: usize) -> Result<String> {
    // Direction is unknown here (e.g., `translate_prompt` and batch fallbacks), so never reuse
    // session KV across potentially different language pairs.
    self.translate_prompt_with_prefix(None, prompt, max_new)
  }

  /// [`Self::translate_formatted`] with the language pair in the prefix key, so a change of
  /// direction can never reuse the previous direction's KV.
  fn translate_formatted_for(
    &self,
    source: Option<&str>,
    target: &str,
    prompt: &FormattedPrompt,
    max_new: usize,
  ) -> Result<String> {
    let key = self.prefix_key(source, target, client_scope());
    self.translate_prompt_with_prefix(Some(&key), prompt, max_new)
  }

  fn encode_prompt(&self, prompt: &FormattedPrompt) -> Vec<u32> {
    self.family.encode_prompt(prompt)
  }

  /// Decodes generated token IDs, trimming each transcript's surrounding whitespace.
  fn decode_all(&self, outs: &[Vec<u32>]) -> Vec<String> {
    outs.iter().map(|ids| self.family.decode(ids).trim().to_string()).collect()
  }

  /// [`Engine::translate_prompt`], reusing the KV prefix `key` identifies across calls.
  pub(crate) fn translate_prompt_with_prefix(
    &self,
    key: Option<&prefix::PrefixKey>,
    prompt: &FormattedPrompt,
    max_new: usize,
  ) -> Result<String> {
    let ids = self.encode_prompt(prompt);
    let cols = self.geom.max_pos.min(MAX_CTX);
    if ids.len() + 1 >= cols {
      bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
    }
    let limit = max_new.min(cols - ids.len());
    let out_ids = match &self.backend {
      DeviceBackend::Gpu(g) => self.run_gpu(&g.0, &g.1, &ids, limit, key)?,
      DeviceBackend::Cpu(on) => self.run_cpu(on, &ids, limit, key),
      DeviceBackend::Ane(..) => bail!("translator does not run on ANE"),
    };
    Ok(self.family.decode(&out_ids).trim().to_string())
  }

  /// Translates independent prompts together on GPU when supported; falls back to sequential
  /// [`Self::translate_prompt`] on CPU or when batched decode is unavailable.
  #[cfg(all(test, feature = "hub"))]
  pub(crate) fn translate_batch_prompts(
    &self,
    prompts: &[&str],
    max_new: usize,
  ) -> Result<Vec<String>> {
    let owned: Vec<FormattedPrompt> =
      prompts.iter().map(|&p| FormattedPrompt::Single(p.to_owned())).collect();
    let capped: Vec<(&FormattedPrompt, usize)> = owned.iter().map(|p| (p, max_new)).collect();
    self.translate_batch_prompts_capped(&capped)
  }

  fn encode_batch_prompts(
    &self,
    prompts: &[(&FormattedPrompt, usize)],
    cols: usize,
  ) -> Result<Vec<(Vec<u32>, usize)>> {
    let mut items = Vec::with_capacity(prompts.len());
    for (p, cap) in prompts {
      let ids = self.encode_prompt(p);
      if ids.len() + 1 >= cols {
        bail!("translation prompt ({} tokens) exceeds context limit ({cols})", ids.len());
      }
      items.push((ids, *cap));
    }
    Ok(items)
  }

  /// Translates independent `(prompt, max_new)` pairs, batching on GPU when supported.
  pub(crate) fn translate_batch_prompts_capped(
    &self,
    prompts: &[(&FormattedPrompt, usize)],
  ) -> Result<Vec<String>> {
    if prompts.is_empty() {
      return Ok(Vec::new());
    }
    if prompts.len() == 1 {
      return Ok(vec![self.translate_formatted(prompts[0].0, prompts[0].1)?]);
    }
    if let DeviceBackend::Gpu(g) = &self.backend {
      match &g.1 {
        OnGpu::Qwen35 { lm, rope } => {
          let cols = self.geom.max_pos.min(MAX_CTX);
          let items = self.encode_batch_prompts(prompts, cols)?;
          // `generate_batch_stream` schedules longest-first itself and returns caller order.
          let refs: Vec<&[u32]> = items.iter().map(|(ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> =
            items.iter().map(|(ids, cap)| (*cap).min(cols.saturating_sub(ids.len() + 1))).collect();
          let outs =
            lm.generate_batch_stream(&g.0, &refs, &caps, 32, |id| self.family.is_stop(id), rope)?;
          return Ok(self.decode_all(&outs));
        }
        OnGpu::Dense { lm, rope, .. } => {
          // The batched step handles a model with or without learned Q/K head norms (the kernel
          // skips them and rotates interleaved pairs); the Q8_0 KV pack needs hd %32 == 0.
          if prompts.len() >= 2
            && self.geom.head_dim.is_multiple_of(32)
            && self.geom.head_dim <= 128
          {
            return self.translate_dense_batched(&g.0, lm, rope, prompts);
          }
        }
        OnGpu::Gemma3 { lm, rope, .. } => {
          let cols = self.geom.max_pos.min(MAX_CTX);
          let items = self.encode_batch_prompts(prompts, cols)?;
          let refs: Vec<&[u32]> = items.iter().map(|(ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> = items.iter().map(|(_, cap)| *cap).collect();
          let lanes = dense_batch_lanes(&self.geom, items.len());
          let outs = lm.generate_batch_stream(
            &g.0,
            &refs,
            &caps,
            lanes,
            |id| self.family.is_stop(id),
            rope,
          )?;
          return Ok(self.decode_all(&outs));
        }
        OnGpu::Gemma4 { lm, .. } => {
          let cols = self.geom.max_pos.min(MAX_CTX);
          let items = self.encode_batch_prompts(prompts, cols)?;
          let lanes = dense_batch_lanes(&self.geom, items.len());
          let refs: Vec<&[u32]> = items.iter().map(|(ids, _)| ids.as_slice()).collect();
          let caps: Vec<usize> = items.iter().map(|(_, cap)| *cap).collect();
          let outs =
            lm.generate_batch_stream(&g.0, &refs, &caps, lanes, |id| self.family.is_stop(id))?;
          return Ok(self.decode_all(&outs));
        }
      }
    }
    prompts.iter().map(|(p, cap)| self.translate_formatted(p, *cap)).collect()
  }

  fn translate_dense_batched(
    &self,
    gpu: &Gpu,
    lm: &GpuLm,
    rope: &[f32],
    prompts: &[(&FormattedPrompt, usize)],
  ) -> Result<Vec<String>> {
    let cols = self.geom.max_pos.min(MAX_CTX);
    let items = self.encode_batch_prompts(prompts, cols)?;
    let lanes = dense_batch_lanes(&self.geom, items.len());
    let max_prompt_all = items.iter().map(|(ids, _)| ids.len()).max().unwrap_or(1);
    let max_need = items
      .iter()
      .map(|(ids, cap)| ids.len() + (*cap).min(cols.saturating_sub(ids.len() + 1)))
      .max()
      .unwrap_or(1);
    let buf_cols = max_need.min(cols);
    let bufs = lm.batch_buffers_q8(gpu, max_prompt_all, buf_cols, lanes, rope);
    let vocab = self.geom.vocab_size;

    let mut state = DenseBatchLoop {
      gpu,
      lm,
      bufs: &bufs,
      family: &self.family,
      items: &items,
      out: vec![Vec::new(); items.len()],
      sched: LaneScheduler::<ActiveLane>::from_lpt(lanes, items.len(), |i| items[i].0.len()),
      lanes,
      buf_cols,
      vocab,
      prefill_id_buf: gpu.buffer(max_prompt_all.max(1)),
      prefill_read: gpu.readback(1),
      pre_groups: Groups::new(),
      bits_buf: Vec::with_capacity(max_prompt_all),
      out_bufs: [gpu.buffer((DENSE_AHEAD + 1) * lanes), gpu.buffer((DENSE_AHEAD + 1) * lanes)],
      pos_bufs: [gpu.buffer(lanes), gpu.buffer(lanes)],
      read_buf: gpu.readback((DENSE_AHEAD + 1) * lanes),
      fresh_groups: [Groups::new(), Groups::new()],
      spec_groups: [Groups::new(), Groups::new()],
      tok_bits: vec![0.0f32; lanes],
      pos_bits: vec![0.0f32; lanes],
    };
    state.refill()?;
    drive_speculative(&mut state, |rec, meanwhile| gpu.finish(rec, meanwhile))?;

    Ok(self.decode_all(&state.out))
  }

  fn run_cpu(
    &self,
    on: &OnCpu,
    prompt: &[u32],
    max_new: usize,
    key: Option<&prefix::PrefixKey>,
  ) -> Vec<u32> {
    match on {
      // Gated DeltaNet keeps recurrent state, not an append-only KV cache: no prefix reuse.
      OnCpu::Qwen35 { lm, rope } => lm.generate(prompt, max_new, rope),
      OnCpu::Gemma3 { lm, rope } => lm.generate(prompt, max_new, rope),
      OnCpu::Gemma4(lm) => lm.generate(prompt, max_new),
      OnCpu::Dense { lm, rope, prefix } => {
        let prefill = prompt.len();
        let last_slot = prefill - 1;
        // Without a key the run is independent: leave the session's cache untouched.
        let mut run = key.map(|k| PrefixRun::begin(prefix, Some(k), prompt));
        // `Cache::ensure` grows it, so only the reused positions must already be stored.
        let (reuse, mut cache) = match run.as_mut() {
          Some(r) => r.take_or_build(
            last_slot,
            |c, reuse| reuse == 0 || c.cols() >= reuse,
            || lm.cache(prefill + max_new),
          ),
          None => (0, lm.cache(prefill + max_new)),
        };
        let mut scratch = lm.scratch();
        if prefill - 1 > reuse {
          let x = lm.embed(&prompt[reuse..last_slot]);
          lm.rows(&mut cache, x, reuse, rope, false);
        }
        let first = lm.step_argmax(&mut cache, &mut scratch, prompt[last_slot], last_slot, rope);
        let out = greedy(
          first,
          prefill,
          max_new,
          |id| self.family.is_stop(id),
          |tok, pos| lm.step_argmax(&mut cache, &mut scratch, tok, pos, rope),
        );
        if let Some(mut r) = run {
          r.restore(cache);
          r.commit();
        }
        out
      }
    }
  }

  fn run_gpu(
    &self,
    gpu: &Gpu,
    on: &OnGpu,
    prompt: &[u32],
    max_new: usize,
    key: Option<&prefix::PrefixKey>,
  ) -> Result<Vec<u32>> {
    let prefill = prompt.len();
    let cols = (prefill + max_new).min(self.geom.max_pos.min(MAX_CTX));
    let limit = max_new.min(cols.saturating_sub(prefill));
    if prefill == 0 || limit == 0 {
      return Ok(Vec::new());
    }
    let cap = prefill + limit + 1;
    let last_slot = prefill - 1;
    let vocab = self.geom.vocab_size;
    let is_stop = |id: u32| self.family.is_stop(id);

    match on {
      OnGpu::Dense { lm, rope, prefix } => match key {
        Some(k) => {
          let mut run = PrefixRun::begin(prefix, Some(k), prompt);
          // `Buffers` are reusable only while they still cover this call: `x`, `y`, `qkv`, ... are
          // sized from the `rows` given at creation and the KV cache from `cols`, so reusing a
          // smaller one would write out of bounds. Dropping it also drops its KV, so no prefix is
          // reused then: the run starts at token 0.
          let (reuse, bufs): (usize, GpuBuffers) = run.take_or_build(
            last_slot,
            |b, reuse| b.rows >= (last_slot - reuse).max(1) && b.cols >= prefill + limit,
            || lm.buffers(gpu, prefill.max(1), cols, rope),
          );
          let prefill_rows = last_slot - reuse;
          let out = {
            let (id_buf, read_buf) = run.slot.io.prepare(gpu, prompt, cap);
            decode_gpu_steps(
              gpu,
              id_buf,
              read_buf,
              last_slot,
              limit,
              is_stop,
              |pass| {
                if prefill_rows > 0 {
                  lm.record_embed(pass, &bufs, (id_buf, reuse), prefill_rows, 0);
                  lm.record_rows(pass, &bufs, prefill_rows, reuse);
                }
              },
              |pass, slot| {
                lm.record_step(pass, &bufs, (id_buf, slot), slot);
                pass.argmax(&bufs.logits, (id_buf, slot + 1), vocab);
              },
            )
          }?;
          // A failed run may leave partial rows in the cache, so keep it only on success.
          run.restore(bufs);
          run.commit();
          Ok(out)
        }
        // Without a key the run is independent: leave the session's buffers untouched.
        None => {
          let mut local_io = RunIoSlot::default();
          let (id_buf, read_buf) = local_io.prepare(gpu, prompt, cap);
          let bufs = lm.buffers(gpu, prefill.max(1), cols, rope);
          decode_gpu_steps(
            gpu,
            id_buf,
            read_buf,
            last_slot,
            limit,
            is_stop,
            |pass| {
              lm.record_embed(pass, &bufs, (id_buf, 0), last_slot, 0);
              lm.record_rows(pass, &bufs, last_slot, 0);
            },
            |pass, slot| {
              lm.record_step(pass, &bufs, (id_buf, slot), slot);
              pass.argmax(&bufs.logits, (id_buf, slot + 1), vocab);
            },
          )
        }
      },
      // Gated DeltaNet keeps recurrent state, not an append-only KV cache: no prefix reuse.
      OnGpu::Qwen35 { lm, rope } => {
        let mut local_io = RunIoSlot::default();
        let (id_buf, read_buf) = local_io.prepare(gpu, prompt, cap);
        let bufs = lm.buffers(gpu, prefill.max(1), cols, rope);
        decode_gpu_steps(
          gpu,
          id_buf,
          read_buf,
          last_slot,
          limit,
          is_stop,
          |pass| {
            lm.record_embed(pass, &bufs, (id_buf, 0), last_slot, 0);
            lm.record_rows(pass, &bufs, last_slot, 0);
          },
          |pass, slot| {
            lm.record_step(pass, &bufs, (id_buf, slot), slot);
            pass.argmax(&bufs.logits, (id_buf, slot + 1), vocab);
          },
        )
      }
      // Sliding-window KV is an append-only cache: older rows stay valid while attention masks
      // each layer's window, so exact common-prefix reuse works the same as `OnGpu::Dense`. Always
      // lock `prefix` so keyless calls keep reusing buffers and clear stale prefix state.
      OnGpu::Gemma3 { lm, rope, prefix } => {
        let mut run = PrefixRun::begin(prefix, key, prompt);
        let (reuse, bufs) = run.take_or_build(
          last_slot,
          |b, reuse| b.rows >= (last_slot - reuse).max(1) && b.cols >= prefill + limit,
          || lm.buffers(gpu, prefill.max(1), cols, rope),
        );
        let prefill_rows = last_slot - reuse;
        let out = {
          let (id_buf, read_buf) = run.slot.io.prepare(gpu, prompt, cap);
          decode_gpu_steps(
            gpu,
            id_buf,
            read_buf,
            last_slot,
            limit,
            is_stop,
            |pass| {
              if prefill_rows > 0 {
                lm.record_embed(pass, &bufs, (id_buf, reuse), prefill_rows, 0);
                lm.record_rows(pass, &bufs, prefill_rows, reuse);
              }
            },
            |pass, slot| {
              lm.record_step(pass, &bufs, (id_buf, slot), slot);
              pass.argmax(&bufs.logits, (id_buf, slot + 1), vocab);
            },
          )
        };
        // A failed run may leave partial rows in the cache, but dropping `run` clears the session:
        // keep the buffers either way.
        run.restore(bufs);
        let out = out?;
        run.commit();
        Ok(out)
      }
      // Sliding-window KV is append-only; lock `prefix` before `lm.cache` so even a direction-less
      // call clears stale session bookkeeping when it overwrites the shared cache.
      OnGpu::Gemma4 { lm, prefix } => {
        let mut run = PrefixRun::begin(prefix, key, prompt);
        let requested_reuse = run.plan(last_slot);
        let (mut guard, reused) =
          lm.cache_reused(gpu, (last_slot - requested_reuse).max(1), prefill.max(1), cols);
        let reuse = if reused { requested_reuse } else { 0 };
        run.rollback(reuse);
        let tokens = {
          let (id_buf, read_buf) = run.slot.io.prepare(gpu, prompt, cap);
          let gemma4::GpuCache { buffers, pre_groups, step_groups, ple } = guard.as_mut().unwrap();
          let bufs: &gemma4::GpuBuffers = buffers;
          let mut tokens = Vec::with_capacity(limit);
          let prefill_rows = last_slot - reuse;
          if prefill_rows > 0 {
            lm.fill_ple_tok(gpu, bufs, &prompt[reuse..last_slot], ple);
            let _ = gpu.run(pre_groups, id_buf, read_buf, 1, |pass| {
              lm.record_rows(pass, bufs, (id_buf, reuse), prefill_rows, reuse);
            })?;
          }
          let mut cur = prompt[last_slot];
          for i in 0..limit {
            let slot = last_slot + i;
            lm.fill_ple_tok(gpu, bufs, &[cur], ple);
            let got = gpu.run(step_groups, id_buf, read_buf, slot + 2, |pass| {
              lm.record_step(pass, bufs, (id_buf, slot), slot);
              pass.argmax(&bufs.logits, (id_buf, slot + 1), vocab);
            })?;
            let next = got[slot + 1].to_bits();
            if is_stop(next) {
              break;
            }
            tokens.push(next);
            cur = next;
          }
          Ok::<_, crate::Error>(tokens)
        }?;
        run.commit();
        Ok(tokens)
      }
    }
  }
}

#[allow(clippy::too_many_arguments)]
fn decode_gpu_steps(
  gpu: &Gpu,
  id_buf: &Buffer,
  read_buf: &Buffer,
  last_slot: usize,
  limit: usize,
  is_stop: impl Fn(u32) -> bool,
  record_pre: impl Fn(&mut Pass),
  record_step: impl Fn(&mut Pass, usize),
) -> Result<Vec<u32>> {
  let mut pre_groups = Groups::new();
  let mut step_groups = Groups::new();
  let mut out = Vec::with_capacity(limit);
  let push_batch = |out: &mut Vec<u32>, vals: &[f32]| -> bool {
    for &val in vals {
      let id = val.to_bits();
      if is_stop(id) {
        return true;
      }
      out.push(id);
    }
    false
  };

  let n0 = AHEAD.min(limit);
  let got = gpu.run(&mut pre_groups, id_buf, read_buf, last_slot + n0 + 1, |pass| {
    if last_slot > 0 {
      record_pre(pass);
    }
    for i in 0..n0 {
      record_step(pass, last_slot + i);
    }
  })?;
  if push_batch(&mut out, &got[last_slot + 1..]) || out.len() >= limit {
    return Ok(out);
  }

  let step_batch = |off: usize| AHEAD.min(limit - off);
  let mut cur_off = out.len();
  let mut cur_n = step_batch(cur_off);
  let mut rec =
    gpu.record(&mut step_groups, id_buf, read_buf, last_slot + cur_off + cur_n + 1, |pass| {
      for i in 0..cur_n {
        record_step(pass, last_slot + cur_off + i);
      }
    });
  loop {
    let next_off = cur_off + cur_n;
    let next_n = step_batch(next_off);
    let mut next_rec = None;
    let got = gpu.finish(rec, || {
      if next_n > 0 {
        next_rec = Some(gpu.record(
          &mut step_groups,
          id_buf,
          read_buf,
          last_slot + next_off + next_n + 1,
          |pass| {
            for i in 0..next_n {
              record_step(pass, last_slot + next_off + i);
            }
          },
        ));
      }
    })?;
    if push_batch(&mut out, &got[last_slot + cur_off + 1..]) {
      return Ok(out);
    }
    let Some(nr) = next_rec else {
      break;
    };
    cur_off = next_off;
    cur_n = next_n;
    rec = nr;
  }
  Ok(out)
}

const DENSE_AHEAD: usize = 4;

struct DenseBatchLoop<'a> {
  gpu: &'a Gpu,
  lm: &'a GpuLm,
  bufs: &'a GpuBuffers,
  family: &'a FamilyTok,
  items: &'a [(Vec<u32>, usize)],
  out: Vec<Vec<u32>>,
  sched: LaneScheduler<ActiveLane>,
  lanes: usize,
  buf_cols: usize,
  vocab: usize,
  prefill_id_buf: Buffer,
  prefill_read: Buffer,
  pre_groups: Groups,
  bits_buf: Vec<f32>,
  out_bufs: [Buffer; 2],
  pos_bufs: [Buffer; 2],
  read_buf: Buffer,
  fresh_groups: [Groups; 2],
  spec_groups: [Groups; 2],
  tok_bits: Vec<f32>,
  pos_bits: Vec<f32>,
}

impl DenseBatchLoop<'_> {
  fn record_steps(
    lm: &GpuLm,
    bufs: &GpuBuffers,
    [lanes, vocab]: [usize; 2],
    pass: &mut Pass,
    plan: BatchPlan,
    out: &Buffer,
    pos: &Buffer,
  ) {
    let mut active_lanes = [0usize; 8];
    let na = plan.mask.write_lanes(&mut active_lanes);
    let compact_mask = plan.mask.compact_mask();
    let rec_mask = plan.mask.physical_mask();
    let width = lm.logits_width();
    for k in 0..plan.steps {
      lm.record_batch_step_fast(
        pass,
        bufs,
        &active_lanes[..na],
        (out, k * na),
        pos,
        plan.max_pos + k,
      );
      pass.q35_argmax_b(
        &bufs.logits,
        &bufs.arg_scratch,
        out,
        na,
        vocab,
        width,
        (k + 1) * na,
        compact_mask,
      );
      pass.q35_inc_pos(pos, lanes, rec_mask);
    }
  }
}

impl SpeculativeLoop for DenseBatchLoop<'_> {
  type Recorded = crate::gpu::Recorded;
  type Output = Vec<f32>;
  type Error = crate::Error;

  fn active_mask(&self) -> LaneMask {
    self.sched.active_mask()
  }

  fn budget(&self, _mask: LaneMask, after: usize) -> usize {
    self.sched.budget(&self.out, None, after, DENSE_AHEAD)
  }

  fn max_pos(&self) -> usize {
    self.sched.max_pos()
  }

  fn record_fresh(&mut self, plan: BatchPlan) -> Self::Recorded {
    let na = plan.mask.len();
    self.sched.write_positions(&mut self.pos_bits, 0);
    self.sched.write_tokens(plan.mask, &mut self.tok_bits);
    self.gpu.write(&self.out_bufs[plan.ping], &self.tok_bits[..na]);
    self.gpu.write(&self.pos_bufs[plan.ping], &self.pos_bits);
    let (lm, bufs, lanes, vocab) = (self.lm, self.bufs, self.lanes, self.vocab);
    let (out_buf, pos_buf) = (&self.out_bufs[plan.ping], &self.pos_bufs[plan.ping]);
    self.gpu.record(
      &mut self.fresh_groups[plan.ping],
      out_buf,
      &self.read_buf,
      (plan.steps + 1) * na,
      |pass| {
        Self::record_steps(lm, bufs, [lanes, vocab], pass, plan, out_buf, pos_buf);
      },
    )
  }

  fn record_spec(&mut self, prev: BatchPlan, plan: BatchPlan) -> Option<Self::Recorded> {
    if plan.max_pos + plan.steps >= self.bufs.cols {
      return None;
    }
    let na = plan.mask.len();
    self.sched.write_positions(&mut self.pos_bits, prev.steps);
    self.gpu.write(&self.pos_bufs[plan.ping], &self.pos_bits);
    let (lm, bufs, lanes, vocab) = (self.lm, self.bufs, self.lanes, self.vocab);
    let (prev_out, next_out, next_pos) =
      (&self.out_bufs[prev.ping], &self.out_bufs[plan.ping], &self.pos_bufs[plan.ping]);
    Some(self.gpu.record(
      &mut self.spec_groups[plan.ping],
      next_out,
      &self.read_buf,
      (plan.steps + 1) * na,
      |pass| {
        pass.q35_copy_u32(prev_out, prev.steps * na, next_out, 0, na);
        Self::record_steps(lm, bufs, [lanes, vocab], pass, plan, next_out, next_pos);
      },
    ))
  }

  fn accept(&mut self, plan: BatchPlan, output: &Self::Output) -> bool {
    let na = plan.mask.len();
    let mut stopped = false;
    plan.mask.for_each_lane(|ci, lane| {
      let Some(mut st) = self.sched.take(lane) else { return };
      let mut keep_lane = true;
      for s in 0..plan.steps {
        let token = output[(s + 1) * na + ci].to_bits();
        if !lanes::accept_token_guarded(
          &mut self.out[st.item],
          token,
          st.limit,
          |id| self.family.is_stop(id),
          4,
          12,
          4,
        ) {
          stopped = true;
          keep_lane = false;
          break;
        }
        st.cur_tok = token;
        st.pos += 1;
      }
      if keep_lane {
        self.sched.set(lane, st);
      }
    });
    stopped
  }

  fn refill(&mut self) -> Result<bool> {
    let (gpu, lm, bufs, items, buf_cols) =
      (self.gpu, self.lm, self.bufs, self.items, self.buf_cols);
    let (prefill_id_buf, prefill_read, pre_groups, bits_buf) =
      (&self.prefill_id_buf, &self.prefill_read, &mut self.pre_groups, &mut self.bits_buf);
    let filled = self.sched.try_refill(|lane, oi| -> Result<Option<ActiveLane>> {
      let ids = &items[oi].0;
      let Some(&last_tok) = ids.last() else {
        return Ok(None);
      };
      let limit = items[oi].1.min(buf_cols.saturating_sub(ids.len()));
      if limit == 0 {
        return Ok(None);
      }
      let last_slot = ids.len() - 1;
      bits_buf.clear();
      bits_buf.extend(ids[..last_slot].iter().map(|&id| f32::from_bits(id)));
      if bits_buf.is_empty() {
        bits_buf.push(0.0);
      }
      gpu.write(prefill_id_buf, bits_buf);
      gpu.run(pre_groups, prefill_id_buf, prefill_read, 1, |pass| {
        if last_slot > 0 {
          lm.record_embed(pass, bufs, (prefill_id_buf, 0), last_slot, 0);
          lm.record_rows_at(pass, bufs, last_slot, 0, lane);
        }
      })?;
      Ok(Some(ActiveLane { item: oi, cur_tok: last_tok, pos: last_slot, limit }))
    })?;
    Ok(!filled.is_empty())
  }
}

/// The prompt template a model family uses, part of a [`prefix::PrefixKey`].
fn template_id(arch: Arch) -> &'static str {
  match arch {
    Arch::HunyuanDense => "hunyuan-dense-chat",
    Arch::Qwen3 => "qwen3-chat",
    Arch::Qwen35 => "qwen35-inst-trans",
    Arch::Gemma3 => "gemma3-chat",
    Arch::Gemma4 => "gemma4-subtitle-chat",
    Arch::Llama => "riva-chat",
  }
}

/// The model's identity in a [`prefix::PrefixKey`]: the family and the geometry that shapes its
/// KV, so a differently sized model never shares a prefix.
fn model_id(geom: &ModelGeom, arch: Arch) -> prefix::ModelId {
  prefix::ModelId {
    arch,
    layers: geom.layers,
    heads: geom.heads,
    kv_heads: geom.kv_heads,
    head_dim: geom.head_dim,
    vocab_size: geom.vocab_size,
  }
}

/// A per-cue generation cap that keeps short subtitle lines from stalling a batch.
fn cue_max_new(source_text: &str, max_new: usize) -> usize {
  if max_new < 64 {
    return max_new;
  }
  let src_tokens = estimate_src_tokens(source_text);
  (src_tokens.saturating_mul(3) + 48).clamp(64, max_new)
}

fn estimate_src_tokens(text: &str) -> usize {
  let mut n = 0usize;
  for tok in text.split_whitespace() {
    let mut cjk = 0usize;
    let mut non_cjk = 0usize;
    for c in tok.chars() {
      if is_cjk(c) {
        cjk += 1;
      } else {
        non_cjk += 1;
      }
    }
    n += cjk + non_cjk.div_ceil(4).max(usize::from(non_cjk > 0));
  }
  n.max(1)
}

/// Max concurrent dense decode lanes for a batched translation.
fn dense_batch_lanes(geom: &ModelGeom, prompts: usize) -> usize {
  let max = if geom.hidden >= 2560 { 4 } else { 8 };
  prompts.min(max).max(1)
}

static NEXT_CLIENT_SCOPE: AtomicU64 = AtomicU64::new(1);

thread_local! {
  /// The client scope of this thread's translations, part of a [`prefix::PrefixKey`].
  ///
  /// One thread is one client here: `serve` handles each connection on its own thread, so two
  /// clients never share a cached prefix, while a CLI's consecutive cues run on one thread and
  /// reuse theirs. Ids come from a counter starting at 1 and are never reused, so a later thread
  /// can never read an earlier client's KV; `0` disables reuse entirely.
  static CLIENT_SCOPE: u64 = NEXT_CLIENT_SCOPE.fetch_add(1, Ordering::Relaxed);
}

fn client_scope() -> u64 {
  // During thread teardown the scope is already gone; `0` disables reuse, never panics.
  CLIENT_SCOPE.try_with(|&id| id).unwrap_or(0)
}

fn prefix_key_for(
  geom: &ModelGeom,
  arch: Arch,
  device: &Device,
  source_lang: Option<&str>,
  target_lang: &str,
  client_scope: u64,
) -> prefix::PrefixKey {
  prefix::PrefixKey {
    model_id: model_id(geom, arch),
    adapter_digest: None, // `Engine` holds no adapter.
    template_id: template_id(arch),
    source_lang: source_lang.map(str::to_owned),
    target_lang: target_lang.to_owned(),
    backend: device.api,
    precision: "f16", // The KV cache is F16 on the GPU and the CPU.
    client_scope,
  }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod client_scope_tests {
  use super::client_scope;

  #[test]
  fn client_scope_is_stable_per_thread_and_distinct_across_threads() {
    let here = client_scope();
    assert_eq!(here, client_scope());
    assert_ne!(here, 0);
    let other = std::thread::spawn(client_scope).join().unwrap();
    assert_ne!(here, other);
  }
}

#[cfg(test)]
mod refactor_invariant_tests {
  use std::sync::Mutex;

  use super::{Arch, PrefixRun, PrefixSlot, greedy, prefix};

  fn test_key() -> prefix::PrefixKey {
    prefix::PrefixKey {
      model_id: prefix::ModelId {
        arch: Arch::Qwen3,
        layers: 1,
        heads: 1,
        kv_heads: 1,
        head_dim: 4,
        vocab_size: 16,
      },
      adapter_digest: None,
      template_id: "t",
      source_lang: Some("en".into()),
      target_lang: "de".into(),
      backend: crate::gpu::Api::Cpu,
      precision: "f16",
      client_scope: 1,
    }
  }

  fn test_budget() -> prefix::KvBudget {
    prefix::KvBudget { layers: 1, max_tokens: 16, kv_heads: 1, head_dim: 4, element_bytes: 2 }
  }

  #[test]
  fn prefix_run_commits_and_reuses_then_clears_on_drop_and_unwind() {
    let slot = Mutex::new(PrefixSlot::<usize>::new(test_budget()));
    let key = test_key();

    // First run builds buffers and commits the prompt.
    let mut r = PrefixRun::begin(&slot, Some(&key), &[1, 2, 3, 4]);
    let (reuse, buf) = r.take_or_build(3, |&cap, _| cap >= 4, || 8);
    assert_eq!((reuse, buf), (0, 8));
    r.restore(buf);
    r.commit();

    // Second run with fitting buffer reuses the common prefix excluding the final token.
    let mut r = PrefixRun::begin(&slot, Some(&key), &[1, 2, 3, 4, 5]);
    let (reuse, buf) = r.take_or_build(4, |&cap, _| cap >= 5, || 16);
    assert_eq!((reuse, buf), (4, 8));
    // Early drop without commit clears the session so stale KV is never reused.
    drop(r);
    assert_eq!(slot.lock().unwrap().session.plan(&key, &[1, 2, 3, 4, 5]).prefill_from, 0);
    assert_eq!(slot.lock().unwrap().bufs, None);

    // Re-seed, then confirm a smaller cached buffer forces rebuild with reuse = 0.
    let mut r = PrefixRun::begin(&slot, Some(&key), &[10, 20, 30]);
    let (_, buf) = r.take_or_build(2, |_, _| false, || 4);
    r.restore(buf);
    r.commit();

    let mut r = PrefixRun::begin(&slot, Some(&key), &[10, 20, 30, 40]);
    let (reuse, buf) = r.take_or_build(3, |&cap, _| cap >= 10, || 12);
    assert_eq!((reuse, buf), (0, 12));
    r.restore(buf);
    r.commit();

    // Panic while holding the guard still clears the session on unwind.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
      let mut r = PrefixRun::begin(&slot, Some(&key), &[10, 20, 99, 100]);
      let (reuse, _) = r.take_or_build(3, |&cap, _| cap >= 4, || 12);
      assert_eq!(reuse, 2);
      panic!("simulated failure");
    }));
    assert!(panicked.is_err());
    let guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(guard.session.plan(&key, &[10, 20, 30, 40]).prefill_from, 0);
    drop(guard);

    // Keyless commit clears instead of preserving an older session.
    let mut r = PrefixRun::begin(&slot, Some(&key), &[7, 8, 9]);
    let (_, buf) = r.take_or_build(2, |_, _| false, || 8);
    r.restore(buf);
    r.commit();

    let mut r = PrefixRun::begin(&slot, None, &[1, 2]);
    let (reuse, buf) = r.take_or_build(1, |&cap, _| cap >= 2, || 8);
    assert_eq!((reuse, buf), (0, 8));
    r.restore(buf);
    r.commit();
    let guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(guard.session.plan(&key, &[7, 8, 9]).prefill_from, 0);
    assert_eq!(guard.bufs, Some(8));
  }

  #[test]
  fn greedy_stops_on_eos_and_respects_budget_without_extra_step() {
    let mut calls = Vec::new();
    let out = greedy(
      10,
      5,
      4,
      |id| id == 99,
      |tok, pos| {
        calls.push((tok, pos));
        match tok {
          10 => 11,
          11 => 99,
          _ => 12,
        }
      },
    );
    assert_eq!(out, vec![10, 11]);
    assert_eq!(calls, vec![(10, 5), (11, 6)]);

    let mut calls = Vec::new();
    let capped = greedy(
      1,
      3,
      2,
      |id| id == 99,
      |tok, pos| {
        calls.push((tok, pos));
        tok + 1
      },
    );
    assert_eq!(capped, vec![1, 2]);
    // After accepting the final token allowed by max_new, `step` is not called again.
    assert_eq!(calls, vec![(1, 3)]);

    assert!(greedy(1, 3, 0, |_| false, |_, _| panic!("must not step")).is_empty());
    assert!(greedy(99, 3, 4, |id| id == 99, |_, _| panic!("must not step")).is_empty());
  }
}
