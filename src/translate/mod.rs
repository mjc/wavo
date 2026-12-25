// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Offline text-to-text translation on local GGUF models (`Hy-MT3-1.8B` / `Hy-MT2-1.8B`,
//! `Qwen3`, `Index-Translate-2B` / `qwen35` hybrid Gated DeltaNet + gated full attention, and
//! `TranslateGemma-4B` / `gemma3` with alternating sliding-window and global attention).

mod config;
mod engine;
pub(crate) mod gemma3;
pub(crate) mod gemma4;
#[cfg(test)]
mod goldens;
mod gpu_decode;
pub(crate) mod lanes;
pub(crate) mod prefix;
mod pretok;
mod prompt;
pub(crate) mod qwen35;
pub(crate) mod tekken;
mod tokenizer;
pub(crate) mod unicode;

use std::path::Path;

use config::FamilyTok;
pub(crate) use config::{Arch, DenseTokens, FamilyConfig, FormattedPrompt};
#[cfg(test)]
use config::{Config, DenseConfig, ModelGeom};
pub(crate) use engine::Engine;
use engine::{DEFAULT_MAX_TOKENS, MAX_CTX, cue_max_new, greedy};
#[cfg(test)]
use engine::{PrefixRun, PrefixSlot, client_scope, dense_batch_lanes, model_id, prefix_key_for};
pub(crate) use pretok::hunyuan_pieces;
use pretok::{DecodePiece, decode_pieces, gelu_tanh};
#[cfg(test)]
use prompt::format_prompt;
pub(crate) use prompt::{format_inst_trans, format_prompt_with, format_riva};

use crate::Device;
use crate::ane::ComputeTarget;
#[cfg(test)]
use crate::ane::Target;
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::whisper::tokenizer::{Merges, Tokenizer};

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
