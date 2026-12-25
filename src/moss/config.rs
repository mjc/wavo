// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! MOSS-Transcribe-Diarize configuration, `mtd.*` metadata validation, constants, and
//! sample/millisecond duration newtypes.

use crate::error::{Error, Result, bail};
use crate::gguf::Gguf;
use crate::gpu::Vram;

pub(crate) const ARCH: &str = "moss_transcribe_diarize";
/// Maximum single-window length for [`crate::Model::max_audio_ms`] (2 min: 4 encoder chunks).
pub(crate) const WINDOW_MS: u32 = 120_000;
/// Default multi-window length on GPU when audio exceeds [`WINDOW_MS`]: halves per-lane KV so
/// 6–8 windows decode together (~33–40% faster on long episodes/movies and safer on modest VRAM).
pub(crate) const GPU_LONG_WINDOW_MS: u32 = 60_000;
/// Samples per millisecond at MOSS's fixed 16 kHz mono input rate.
pub(super) const SAMPLES_PER_MS: usize = 16;
/// Peak amplitude below which a recording is treated as digital silence (~-80 dBFS).
pub(super) const SILENCE_PEAK: f32 = 1e-4;
/// Maximum consecutive identical `(speaker, text)` segments kept before breaking a decode loop.
pub(super) const MAX_REPEAT_SEGMENTS: usize = 3;

/// Languages MOSS-Transcribe-Diarize supports and their English names for prompt hints.
const LANGUAGE_NAMES: [(&str, &str); 32] = [
  ("zh", "Chinese"),
  ("en", "English"),
  ("yue", "Cantonese"),
  ("ar", "Arabic"),
  ("de", "German"),
  ("fr", "French"),
  ("es", "Spanish"),
  ("pt", "Portuguese"),
  ("id", "Indonesian"),
  ("it", "Italian"),
  ("ko", "Korean"),
  ("ru", "Russian"),
  ("th", "Thai"),
  ("vi", "Vietnamese"),
  ("ja", "Japanese"),
  ("tr", "Turkish"),
  ("hi", "Hindi"),
  ("ms", "Malay"),
  ("nl", "Dutch"),
  ("sv", "Swedish"),
  ("da", "Danish"),
  ("fi", "Finnish"),
  ("pl", "Polish"),
  ("cs", "Czech"),
  ("fil", "Filipino"),
  ("tl", "Tagalog"),
  ("fa", "Persian"),
  ("el", "Greek"),
  ("ro", "Romanian"),
  ("hu", "Hungarian"),
  ("mk", "Macedonian"),
  ("ur", "Urdu"),
];

pub(crate) const LANGUAGES: [&str; 32] = [
  "zh", "en", "yue", "ar", "de", "fr", "es", "pt", "id", "it", "ko", "ru", "th", "vi", "ja", "tr",
  "hi", "ms", "nl", "sv", "da", "fi", "pl", "cs", "fil", "tl", "fa", "el", "ro", "hu", "mk", "ur",
];

pub(super) fn language_name(code: &str) -> &str {
  LANGUAGE_NAMES.iter().find(|&&(c, _)| c == code).map_or(code, |&(_, name)| name)
}

pub(super) fn lm_layer_name(i: usize, n: &str) -> String {
  let mapped = match n {
    "norm_attn" => "attn_norm.weight",
    "attn.q" => "attn_q.weight",
    "attn.k" => "attn_k.weight",
    "attn.v" => "attn_v.weight",
    "attn.q_norm" => "attn_q_norm.weight",
    "attn.k_norm" => "attn_k_norm.weight",
    "attn.o" => "attn_o.weight",
    "norm_ffn" => "ffn_norm.weight",
    "ffn.up" => "ffn_up.weight",
    "ffn.gate" => "ffn_gate.weight",
    "ffn.down" => "ffn_down.weight",
    other => other,
  };
  format!("qwen3.blk.{i}.{mapped}")
}

/// Decoder steps in one GPU pass, each reading the token chosen by the one before it.
pub(super) const AHEAD: usize = 8;
/// Decoder steps in one GPU pass when at least [`AHEAD_WIDE_LANES`] lanes run together: a wider
/// pass amortizes the submission and readback over more work, so it pays fewer syncs per token.
pub(super) const AHEAD_WIDE: usize = 12;
/// Active lanes from which [`AHEAD_WIDE`] is used.
const AHEAD_WIDE_LANES: u32 = 6;

/// Decoder steps to record in one pass for `active` live lanes (a bit per lane).
pub(super) fn ahead_for(active: u32) -> usize {
  if active.count_ones() >= AHEAD_WIDE_LANES { AHEAD_WIDE } else { AHEAD }
}

/// Whether `lane` is set in a bit-per-lane `mask`.
pub(super) fn lane_set(mask: u32, lane: usize) -> bool {
  mask & (1 << lane) != 0
}

/// The compact mask of the first `n` active rows a batched kernel records.
pub(super) fn lane_mask(n: usize) -> u32 {
  (1u32 << n) - 1
}

/// GPU KV-cache context cap (112 KiB/token => ~1.8 GiB at 16,384 tokens, fits 8 GiB VRAM).
pub(super) const MAX_GPU_CTX: usize = 16_384;
/// Minimum tokens reserved for generation after the prompt.
pub(super) const MIN_GEN_RESERVE: usize = 128;
/// Windows decoded together at most: a 16-lane wave runs as two 8-row `gemv_b8` passes.
pub(super) const MAX_LANES: usize = 16;
/// Bytes of KV cache batched window decoding may use when adapter VRAM is unknown.
const BATCH_KV_BUDGET: usize = 2 << 30;
/// Upper bound on batched KV cache when OS reports >= 16 GiB dedicated VRAM (fits ~14–16 60 s
/// windows together while leaving headroom for weights, encoder and co-resident translation
/// models). Cards at 8 GiB stay at the old 2.5 GiB and 8 lanes.
const MAX_DISCRETE_KV_BUDGET: usize = 5 << 30;
/// Lower bound on batched KV cache for small dedicated GPUs so at least 1–2 windows still run.
const MIN_KV_BUDGET: usize = 512 << 20;
/// KV cap below 16 GiB dedicated VRAM, unchanged from the 8-lane era so 8 GiB cards see no
/// memory change.
const EIGHT_LANE_KV_BUDGET: usize = 2560 << 20;
/// Headroom reserved out of reported dedicated VRAM for weights, encoder, desktop and translator.
const VRAM_RESERVE: u64 = 2560 << 20;

/// Chooses a safe KV-cache budget from OS-reported usable GPU memory (or a conservative 2 GiB
/// fallback when unknown). [`Vram::AtMost`] never raises the budget above that fallback, while
/// keeping a lower bound from a smaller card (such as 4 GiB -> 768 MiB).
pub(super) fn kv_budget_for_vram(vram: Vram) -> usize {
  let budget_for = |total: u64| {
    let avail = total.saturating_sub(VRAM_RESERVE) / 2;
    let max = if total >= 16 << 30 { MAX_DISCRETE_KV_BUDGET } else { EIGHT_LANE_KV_BUDGET };
    (avail as usize).clamp(MIN_KV_BUDGET, max)
  };
  match vram {
    Vram::Known(total) => budget_for(total),
    Vram::AtMost(total) => budget_for(total).min(BATCH_KV_BUDGET),
    Vram::Unknown => BATCH_KV_BUDGET,
  }
}

/// Lane ceiling from OS-reported usable GPU memory (dedicated VRAM on Linux, or the unified/shared
/// memory estimate on macOS/Windows): 8 up to 8 GiB, then one more lane per 2 GiB up to
/// [`MAX_LANES`] at 24 GiB. Unknown or uncertain memory keeps 8.
pub(super) fn max_lanes_for_vram(vram: Vram) -> usize {
  match vram {
    Vram::Known(total) => (8 + ((total >> 30) as usize).saturating_sub(8) / 2).min(MAX_LANES),
    Vram::AtMost(_) | Vram::Unknown => 8,
  }
}

/// Sample count at 16 kHz mono, with explicit floor vs ceiling millisecond conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Samples(pub(super) usize);

impl Samples {
  pub(super) const fn new(n: usize) -> Self {
    Self(n)
  }

  pub(super) const fn get(self) -> usize {
    self.0
  }

  /// Duration in whole milliseconds, rounding down (used by `transcribe` and `transcribe_batch`).
  pub(super) const fn ms_floor(self) -> Ms {
    Ms((self.0 / SAMPLES_PER_MS) as u32)
  }

  /// Duration in whole milliseconds as `u64`, rounding up (used by `Error::AudioTooLong`).
  pub(super) const fn ms_ceil_u64(self) -> u64 {
    (self.0 as u64).div_ceil(SAMPLES_PER_MS as u64)
  }

  /// Duration in whole milliseconds, rounding up (used by `prepare_with_suffix` for `clip_ms`).
  pub(super) const fn ms_ceil(self) -> Ms {
    Ms(self.ms_ceil_u64() as u32)
  }

  /// Duration in seconds at 16 kHz.
  pub(super) fn seconds(self) -> f64 {
    self.0 as f64 / (SAMPLES_PER_MS * 1000) as f64
  }
}

/// Duration in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Ms(pub(super) u32);

impl Ms {
  pub(super) const fn new(ms: u32) -> Self {
    Self(ms)
  }

  pub(super) const fn get(self) -> u32 {
    self.0
  }

  pub(super) const fn saturating_add(self, extra: Ms) -> Ms {
    Ms(self.0.saturating_add(extra.0))
  }
}

/// Whisper audio encoder dimensions from `mtd.audio.*`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AudioConfig {
  pub mel_bins: usize,
  pub d_model: usize,
  pub layers: usize,
  pub heads: usize,
  pub ffn: usize,
  pub max_src_pos: usize,
  pub scale_embed: bool,
}

/// VQAdaptor bridge parameters from `mtd.adaptor_*` and `mtd.audio_merge_size`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AdaptorConfig {
  pub input_dim: usize,
  pub merge_size: usize,
  pub norm_eps: f32,
}

/// Qwen3 text LM dimensions from `mtd.text.*`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TextConfig {
  pub vocab_size: usize,
  pub hidden: usize,
  pub ffn: usize,
  pub layers: usize,
  pub heads: usize,
  pub kv_heads: usize,
  pub head_dim: usize,
  pub rms_eps: f32,
  pub rope_theta: f32,
  pub max_pos: usize,
  pub tied: bool,
}

/// Audio frontend parameters from `mtd.feat.*`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FrontendConfig {
  pub sample_rate: usize,
  pub n_fft: usize,
  pub hop: usize,
  pub feature_size: usize,
  pub n_samples: usize,
  pub nb_max_frames: usize,
  pub dither: f32,
}

/// Validated metadata for a `moss_transcribe_diarize` GGUF using `mtd.*` keys.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Config {
  pub audio: AudioConfig,
  pub adaptor: AdaptorConfig,
  pub text: TextConfig,
  pub frontend: FrontendConfig,
  pub audio_token_id: u32,
  pub eos_token_id: u32,
  pub pad_token_id: u32,
  pub audio_tokens_per_second: f32,
  pub time_marker_every_seconds: u32,
  pub enable_time_marker: bool,
  pub digit_token_ids: [u32; 10],
  pub default_max_new_tokens: u32,
  pub default_prompt: String,
}

#[allow(dead_code)]
impl Config {
  /// Reads and validates `mtd.*` metadata from an open GGUF.
  pub fn load(g: &Gguf) -> Result<Self> {
    g.check("general.architecture", &[ARCH])?;
    g.check("mtd.audio.act", &["gelu"])?;
    g.check("mtd.audio.scale_embed", &[false])?;
    g.check("mtd.text.tied", &[true])?;

    let u = |key: &str| g.get::<u32>(key).map(|v| v as usize);
    let audio = AudioConfig {
      mel_bins: u("mtd.audio.mel_bins")?,
      d_model: u("mtd.audio.d_model")?,
      layers: u("mtd.audio.n_layers")?,
      heads: u("mtd.audio.n_heads")?,
      ffn: u("mtd.audio.ffn")?,
      max_src_pos: u("mtd.audio.max_src_pos")?,
      scale_embed: g.get::<bool>("mtd.audio.scale_embed")?,
    };
    let adaptor = AdaptorConfig {
      input_dim: u("mtd.adaptor_input_dim")?,
      merge_size: u("mtd.audio_merge_size")?,
      norm_eps: g.get::<f32>("mtd.adaptor_norm_eps")?,
    };
    let text = TextConfig {
      vocab_size: u("mtd.text.vocab_size")?,
      hidden: u("mtd.text.hidden")?,
      ffn: u("mtd.text.ffn")?,
      layers: u("mtd.text.n_layers")?,
      heads: u("mtd.text.n_heads")?,
      kv_heads: u("mtd.text.n_kv_heads")?,
      head_dim: u("mtd.text.head_dim")?,
      rms_eps: g.get::<f32>("mtd.text.rms_eps")?,
      rope_theta: g.get::<f32>("mtd.text.rope_theta")?,
      max_pos: u("mtd.text.max_pos")?,
      tied: true,
    };
    let frontend = FrontendConfig {
      sample_rate: u("mtd.feat.sr")?,
      n_fft: u("mtd.feat.n_fft")?,
      hop: u("mtd.feat.hop")?,
      feature_size: u("mtd.feat.feature_size")?,
      n_samples: u("mtd.feat.n_samples")?,
      nb_max_frames: u("mtd.feat.nb_max_frames")?,
      dither: g.get::<f32>("mtd.feat.dither")?,
    };

    if frontend.sample_rate != 16_000 || frontend.n_fft != 400 || frontend.hop != 160 {
      bail!(
        "unsupported mtd.feat shape: sr={}, n_fft={}, hop={}",
        frontend.sample_rate,
        frontend.n_fft,
        frontend.hop
      );
    }
    if frontend.n_samples == 0
      || frontend.nb_max_frames == 0
      || frontend.n_samples != frontend.nb_max_frames.saturating_mul(frontend.hop)
    {
      bail!(
        "invalid mtd.feat window: n_samples={}, nb_max_frames={}, hop={}",
        frontend.n_samples,
        frontend.nb_max_frames,
        frontend.hop
      );
    }
    if !frontend.dither.is_finite() || frontend.dither != 0.0 {
      bail!("unsupported mtd.feat.dither: {}", frontend.dither);
    }
    if audio.max_src_pos == 0 || frontend.nb_max_frames != audio.max_src_pos.saturating_mul(2) {
      bail!(
        "mtd.feat.nb_max_frames ({}) does not match 2 * mtd.audio.max_src_pos ({})",
        frontend.nb_max_frames,
        audio.max_src_pos
      );
    }
    if audio.mel_bins == 0 || audio.mel_bins != frontend.feature_size {
      bail!(
        "mtd.audio.mel_bins ({}) does not match mtd.feat.feature_size ({})",
        audio.mel_bins,
        frontend.feature_size
      );
    }
    if audio.d_model == 0
      || !audio.d_model.is_multiple_of(32)
      || audio.heads == 0
      || !audio.d_model.is_multiple_of(audio.heads)
    {
      bail!("unsupported mtd.audio shape: d_model={}, heads={}", audio.d_model, audio.heads);
    }
    if adaptor.merge_size == 0
      || audio.max_src_pos < adaptor.merge_size
      || audio.d_model.checked_mul(adaptor.merge_size) != Some(adaptor.input_dim)
    {
      bail!(
        "mtd.adaptor_input_dim ({}) != d_model * audio_merge_size ({}) or max_src_pos ({}) < merge_size ({})",
        adaptor.input_dim,
        audio.d_model.saturating_mul(adaptor.merge_size),
        audio.max_src_pos,
        adaptor.merge_size
      );
    }
    if !adaptor.norm_eps.is_finite() || adaptor.norm_eps <= 0.0 {
      bail!("invalid mtd.adaptor_norm_eps: {}", adaptor.norm_eps);
    }
    if text.hidden == 0
      || !text.hidden.is_multiple_of(32)
      || text.heads == 0
      || text.kv_heads == 0
      || text.head_dim == 0
      || text.head_dim > 128
      || !text.head_dim.is_multiple_of(2)
      || !text.heads.is_multiple_of(text.kv_heads)
    {
      bail!(
        "unsupported mtd.text shape: hidden={}, heads={}, kv_heads={}, head_dim={}",
        text.hidden,
        text.heads,
        text.kv_heads,
        text.head_dim
      );
    }
    if !text.rms_eps.is_finite() || text.rms_eps <= 0.0 {
      bail!("invalid mtd.text.rms_eps: {}", text.rms_eps);
    }
    if !text.rope_theta.is_finite() || text.rope_theta <= 0.0 {
      bail!("invalid mtd.text.rope_theta: {}", text.rope_theta);
    }

    let audio_token_id = g.get::<u32>("mtd.audio_token_id")?;
    let eos_token_id = g.get::<u32>("mtd.eos_token_id")?;
    let pad_token_id = g.get::<u32>("mtd.pad_token_id")?;
    for (name, id) in [
      ("mtd.audio_token_id", audio_token_id),
      ("mtd.eos_token_id", eos_token_id),
      ("mtd.pad_token_id", pad_token_id),
    ] {
      if id as usize >= text.vocab_size {
        bail!("{name} ({id}) out of range for vocab_size {}", text.vocab_size);
      }
    }

    let audio_tokens_per_second = g.get::<f32>("mtd.audio_tokens_per_second")?;
    let time_marker_every_seconds = g.get::<u32>("mtd.time_marker_every_seconds")?;
    let enable_time_marker = g.get::<bool>("mtd.enable_time_marker")?;
    if !audio_tokens_per_second.is_finite() || audio_tokens_per_second <= 0.0 {
      bail!("invalid mtd.audio_tokens_per_second: {audio_tokens_per_second}");
    }
    if enable_time_marker && time_marker_every_seconds == 0 {
      bail!("mtd.time_marker_every_seconds must be > 0 when mtd.enable_time_marker is true");
    }

    let digit_vec = match g.array::<u32>("mtd.digit_token_ids") {
      Ok(v) => v,
      Err(_) => g
        .array::<i32>("mtd.digit_token_ids")?
        .into_iter()
        .map(|id| {
          u32::try_from(id).map_err(|_| Error::Model(format!("negative digit token id {id}")))
        })
        .collect::<Result<Vec<_>>>()?,
    };
    let digit_token_ids: [u32; 10] = digit_vec.try_into().map_err(|v: Vec<u32>| {
      Error::Model(format!("mtd.digit_token_ids must have 10 entries, got {}", v.len()))
    })?;
    if let Some(&bad) = digit_token_ids.iter().find(|&&id| id as usize >= text.vocab_size) {
      bail!("mtd.digit_token_ids contains {bad} >= vocab_size {}", text.vocab_size);
    }

    let default_max_new_tokens = g.get::<u32>("mtd.default_max_new_tokens")?;
    let default_prompt = g.get::<&str>("mtd.default_prompt")?.to_string();

    Ok(Self {
      audio,
      adaptor,
      text,
      frontend,
      audio_token_id,
      eos_token_id,
      pad_token_id,
      audio_tokens_per_second,
      time_marker_every_seconds,
      enable_time_marker,
      digit_token_ids,
      default_max_new_tokens,
      default_prompt,
    })
  }

  /// Checks the top-level `mudler` tensor names and shapes against this config.
  pub fn check_top_tensors(&self, g: &Gguf) -> Result<()> {
    let (mels, d, src) = (self.audio.mel_bins, self.audio.d_model, self.audio.max_src_pos);
    let (h, v, ain) = (self.text.hidden, self.text.vocab_size, self.adaptor.input_dim);
    let bins = self.frontend.n_fft / 2 + 1;
    let specs: &[(&str, &[usize])] = &[
      ("mel_filters", &[bins, mels]),
      ("enc.conv1.w", &[3, mels, d]),
      ("enc.conv1.b", &[d]),
      ("enc.conv2.w", &[3, d, d]),
      ("enc.conv2.b", &[d]),
      ("enc.pos_embd", &[d, src]),
      ("enc.ln_post.w", &[d]),
      ("enc.ln_post.b", &[d]),
      ("adaptor.fc1.w", &[ain, h]),
      ("adaptor.fc1.b", &[h]),
      ("adaptor.fc2.w", &[h, h]),
      ("adaptor.fc2.b", &[h]),
      ("adaptor.ln.w", &[h]),
      ("adaptor.ln.b", &[h]),
      ("token_embd.weight", &[h, v]),
      ("qwen3.output_norm.weight", &[h]),
    ];
    for &(name, dims) in specs {
      g.tensor(name, dims)?;
    }
    Ok(())
  }

  /// Checks the per-layer encoder and LM tensor names and shapes (used by header-only checks).
  pub fn check_layer_tensors(&self, g: &Gguf) -> Result<()> {
    let (d, f) = (self.audio.d_model, self.audio.ffn);
    for i in 0..self.audio.layers {
      let p = |n: &str| format!("enc.blk.{i}.{n}");
      for (n, dims) in [
        ("attn_ln.w", &[d][..]),
        ("attn_ln.b", &[d]),
        ("attn_q.w", &[d, d]),
        ("attn_q.b", &[d]),
        ("attn_k.w", &[d, d]),
        ("attn_v.w", &[d, d]),
        ("attn_v.b", &[d]),
        ("attn_out.w", &[d, d]),
        ("attn_out.b", &[d]),
        ("ffn_ln.w", &[d]),
        ("ffn_ln.b", &[d]),
        ("ffn_1.w", &[d, f]),
        ("ffn_1.b", &[f]),
        ("ffn_2.w", &[f, d]),
        ("ffn_2.b", &[d]),
      ] {
        g.tensor(&p(n), dims)?;
      }
    }
    let (h, q, kv, hd, lf) = (
      self.text.hidden,
      self.text.heads * self.text.head_dim,
      self.text.kv_heads * self.text.head_dim,
      self.text.head_dim,
      self.text.ffn,
    );
    for i in 0..self.text.layers {
      let p = |n: &str| format!("qwen3.blk.{i}.{n}");
      for (n, dims) in [
        ("attn_norm.weight", &[h][..]),
        ("attn_q.weight", &[h, q]),
        ("attn_k.weight", &[h, kv]),
        ("attn_v.weight", &[h, kv]),
        ("attn_q_norm.weight", &[hd]),
        ("attn_k_norm.weight", &[hd]),
        ("attn_o.weight", &[q, h]),
        ("ffn_norm.weight", &[h]),
        ("ffn_up.weight", &[h, lf]),
        ("ffn_gate.weight", &[h, lf]),
        ("ffn_down.weight", &[lf, h]),
      ] {
        g.tensor(&p(n), dims)?;
      }
    }
    Ok(())
  }

  /// Number of merged audio tokens emitted between consecutive numeric time markers.
  pub fn tokens_per_marker(&self) -> usize {
    (self.audio_tokens_per_second * self.time_marker_every_seconds as f32) as usize
  }
}

#[cfg(test)]
pub(super) mod tests {
  use super::*;
  use crate::gguf::tests::{Builder, parse};

  pub(in crate::moss) fn valid_builder() -> Builder {
    builder_with(&[])
  }

  enum Val<'a> {
    Str(&'a str),
    U32(u32),
    F32(f32),
    I32s(&'a [i32]),
  }

  fn builder_with(overrides: &[(&str, Val<'_>)]) -> Builder {
    let find = |k: &str| overrides.iter().find(|(key, _)| *key == k).map(|(_, v)| v);
    let mut b = Builder::default();
    let s = |b: Builder, k: &str, d: &str| match find(k) {
      Some(Val::Str(v)) => b.str(k, v),
      _ => b.str(k, d),
    };
    let u = |b: Builder, k: &str, d: u32| match find(k) {
      Some(Val::U32(v)) => b.u32(k, *v),
      _ => b.u32(k, d),
    };
    let f = |b: Builder, k: &str, d: f32| match find(k) {
      Some(Val::F32(v)) => b.f32(k, *v),
      _ => b.f32(k, d),
    };
    let i = |b: Builder, k: &str, d: &[i32]| match find(k) {
      Some(Val::I32s(v)) => b.i32s(k, v),
      _ => b.i32s(k, d),
    };
    b = s(b, "general.architecture", ARCH);
    b = u(b, "mtd.text.vocab_size", 151_936);
    b = u(b, "mtd.text.hidden", 1024);
    b = u(b, "mtd.text.ffn", 3072);
    b = u(b, "mtd.text.n_layers", 28);
    b = u(b, "mtd.text.n_heads", 16);
    b = u(b, "mtd.text.n_kv_heads", 8);
    b = u(b, "mtd.text.head_dim", 128);
    b = f(b, "mtd.text.rms_eps", 1e-6);
    b = f(b, "mtd.text.rope_theta", 1_000_000.0);
    b = u(b, "mtd.text.max_pos", 131_072);
    b = b.bool("mtd.text.tied", true);
    b = u(b, "mtd.audio.mel_bins", 80);
    b = u(b, "mtd.audio.d_model", 1024);
    b = u(b, "mtd.audio.n_layers", 24);
    b = u(b, "mtd.audio.n_heads", 16);
    b = u(b, "mtd.audio.ffn", 4096);
    b = u(b, "mtd.audio.max_src_pos", 1500);
    b = s(b, "mtd.audio.act", "gelu");
    b = b.bool("mtd.audio.scale_embed", false);
    b = u(b, "mtd.audio_token_id", 151_671);
    b = u(b, "mtd.audio_merge_size", 4);
    b = u(b, "mtd.adaptor_input_dim", 4096);
    b = f(b, "mtd.adaptor_norm_eps", 1e-6);
    b = u(b, "mtd.feat.sr", 16_000);
    b = u(b, "mtd.feat.n_fft", 400);
    b = u(b, "mtd.feat.hop", 160);
    b = u(b, "mtd.feat.feature_size", 80);
    b = u(b, "mtd.feat.n_samples", 480_000);
    b = u(b, "mtd.feat.nb_max_frames", 3000);
    b = f(b, "mtd.feat.dither", 0.0);
    b = f(b, "mtd.audio_tokens_per_second", 12.5);
    b = u(b, "mtd.time_marker_every_seconds", 5);
    b = b.bool("mtd.enable_time_marker", true);
    b = i(b, "mtd.digit_token_ids", &[15, 16, 17, 18, 19, 20, 21, 22, 23, 24]);
    b = u(b, "mtd.eos_token_id", 151_645);
    b = u(b, "mtd.pad_token_id", 151_643);
    b = u(b, "mtd.default_max_new_tokens", 5120);
    s(b, "mtd.default_prompt", "Transcribe")
  }

  #[test]
  fn loads_valid_mtd_config() {
    let g = parse(valid_builder().build()).unwrap();
    let cfg = Config::load(&g).unwrap();
    assert_eq!(cfg.audio.mel_bins, 80);
    assert_eq!(cfg.audio.d_model, 1024);
    assert_eq!(cfg.audio.layers, 24);
    assert_eq!(cfg.adaptor.input_dim, 4096);
    assert_eq!(cfg.adaptor.merge_size, 4);
    assert_eq!(cfg.adaptor.norm_eps, 1e-6);
    assert_eq!(cfg.text.layers, 28);
    assert_eq!(cfg.text.vocab_size, 151_936);
    assert_eq!(cfg.audio_token_id, 151_671);
    assert_eq!(cfg.eos_token_id, 151_645);
    assert_eq!(cfg.pad_token_id, 151_643);
    assert_eq!(cfg.digit_token_ids, [15, 16, 17, 18, 19, 20, 21, 22, 23, 24]);
    assert_eq!(cfg.time_marker_every_seconds, 5);
    assert_eq!(cfg.tokens_per_marker(), 62);
  }

  #[test]
  fn validates_top_tensors_with_synthesized_shapes() {
    let g = Gguf::with_tensors(&[
      ("mel_filters", &[201, 80], crate::gguf::Type::F32, &[]),
      ("enc.conv1.w", &[3, 80, 1024], crate::gguf::Type::F32, &[]),
      ("enc.conv1.b", &[1024], crate::gguf::Type::F32, &[]),
      ("enc.conv2.w", &[3, 1024, 1024], crate::gguf::Type::F32, &[]),
      ("enc.conv2.b", &[1024], crate::gguf::Type::F32, &[]),
      ("enc.pos_embd", &[1024, 1500], crate::gguf::Type::F32, &[]),
      ("enc.ln_post.w", &[1024], crate::gguf::Type::F32, &[]),
      ("enc.ln_post.b", &[1024], crate::gguf::Type::F32, &[]),
      ("adaptor.fc1.w", &[4096, 1024], crate::gguf::Type::F32, &[]),
      ("adaptor.fc1.b", &[1024], crate::gguf::Type::F32, &[]),
      ("adaptor.fc2.w", &[1024, 1024], crate::gguf::Type::F32, &[]),
      ("adaptor.fc2.b", &[1024], crate::gguf::Type::F32, &[]),
      ("adaptor.ln.w", &[1024], crate::gguf::Type::F32, &[]),
      ("adaptor.ln.b", &[1024], crate::gguf::Type::F32, &[]),
      ("token_embd.weight", &[1024, 151_936], crate::gguf::Type::F32, &[]),
      ("qwen3.output_norm.weight", &[1024], crate::gguf::Type::F32, &[]),
    ]);
    let cfg = Config::load(&parse(valid_builder().build()).unwrap()).unwrap();
    cfg.check_top_tensors(&g).unwrap();

    // Missing tensor must fail clearly.
    let short = Gguf::with_tensors(&[("mel_filters", &[201, 80], crate::gguf::Type::F32, &[])]);
    assert!(cfg.check_top_tensors(&short).is_err());
  }

  #[test]
  fn rejects_invalid_mtd_metadata() {
    let cases = [
      builder_with(&[("general.architecture", Val::Str("qwen3_asr"))]),
      builder_with(&[("mtd.adaptor_input_dim", Val::U32(2048))]),
      builder_with(&[("mtd.feat.feature_size", Val::U32(128))]),
      builder_with(&[("mtd.feat.n_samples", Val::U32(0))]),
      builder_with(&[("mtd.feat.nb_max_frames", Val::U32(1))]),
      builder_with(&[("mtd.adaptor_norm_eps", Val::F32(0.0))]),
      builder_with(&[("mtd.time_marker_every_seconds", Val::U32(0))]),
      builder_with(&[("mtd.audio_token_id", Val::U32(200_000))]),
      builder_with(&[("mtd.digit_token_ids", Val::I32s(&[15, 16, 17]))]),
      builder_with(&[(
        "mtd.digit_token_ids",
        Val::I32s(&[-1, 16, 17, 18, 19, 20, 21, 22, 23, 24]),
      )]),
      Builder::default().str("general.architecture", ARCH),
    ];
    for b in cases {
      let g = parse(b.build()).unwrap();
      assert!(Config::load(&g).is_err());
    }
  }

  #[test]
  fn ahead_widens_with_active_lanes() {
    assert_eq!(ahead_for(0), AHEAD);
    assert_eq!(ahead_for((1 << 5) - 1), AHEAD);
    assert_eq!(ahead_for((1 << 6) - 1), AHEAD_WIDE);
    assert_eq!(ahead_for(u32::MAX), AHEAD_WIDE);
    const { assert!(AHEAD_WIDE > AHEAD) };
  }

  #[test]
  fn kv_budget_scales_safely_with_vram() {
    use crate::gpu::Vram;

    assert_eq!(kv_budget_for_vram(Vram::Unknown), 2 << 30);
    assert_eq!(kv_budget_for_vram(Vram::Known(4 << 30)), 768 << 20);
    assert_eq!(kv_budget_for_vram(Vram::AtMost(4 << 30)), 768 << 20);
    assert_eq!(kv_budget_for_vram(Vram::AtMost(16 << 30)), 2 << 30);
    assert_eq!(kv_budget_for_vram(Vram::Known(6 << 30)), 1792 << 20);
    assert_eq!(kv_budget_for_vram(Vram::Known(8 << 30)), 2560 << 20);
    assert_eq!(kv_budget_for_vram(Vram::Known(16 << 30)), 5 << 30);
    assert_eq!(kv_budget_for_vram(Vram::Known(24 << 30)), 5 << 30);
    assert_eq!(kv_budget_for_vram(Vram::Known(2 << 30)), 512 << 20);

    // 8 GiB cards (RX 5700 XT) keep the old 8-lane ceiling; 16–24 GiB scale up to 12–16.
    assert!(max_lanes_for_vram(Vram::Known(4 << 30)) <= 8);
    assert_eq!(max_lanes_for_vram(Vram::Known(8 << 30)), 8);
    assert_eq!(max_lanes_for_vram(Vram::Unknown), 8);
    assert_eq!(max_lanes_for_vram(Vram::AtMost(16 << 30)), 8);
    assert!((12..=16).contains(&max_lanes_for_vram(Vram::Known(16 << 30))));
    assert_eq!(max_lanes_for_vram(Vram::Known(24 << 30)), 16);
    assert_eq!(max_lanes_for_vram(Vram::Known(64 << 30)), MAX_LANES);
  }

  #[test]
  fn samples_and_ms_preserve_floor_and_ceil_rounding() {
    assert_eq!(Samples::new(0).ms_floor(), Ms::new(0));
    assert_eq!(Samples::new(0).ms_ceil(), Ms::new(0));
    assert_eq!(Samples::new(1).ms_floor(), Ms::new(0));
    assert_eq!(Samples::new(1).ms_ceil(), Ms::new(1));
    assert_eq!(Samples::new(15).ms_floor(), Ms::new(0));
    assert_eq!(Samples::new(15).ms_ceil(), Ms::new(1));
    assert_eq!(Samples::new(16).ms_floor(), Ms::new(1));
    assert_eq!(Samples::new(16).ms_ceil(), Ms::new(1));
    assert_eq!(Samples::new(17).ms_floor(), Ms::new(1));
    assert_eq!(Samples::new(17).ms_ceil(), Ms::new(2));
    assert_eq!(Samples::new(17).ms_ceil_u64(), 2);
    assert_eq!(Ms::new(u32::MAX - 1).saturating_add(Ms::new(10)), Ms::new(u32::MAX));
    assert!((Samples::new(16_000).seconds() - 1.0).abs() < 1e-12);
  }
}
