// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Internal Qwen3-ForcedAligner-0.6B prototype reusing `src/qwen3/`'s mel frontend, audio
//! encoder, and Qwen3 LM (`general.architecture == "qwen3_forced_aligner"`).
//!
//! One causal forward pass aligns caller-supplied text against 16 kHz mono audio:
//! `<|audio_start|>` + `T_enc` encoder rows + `<|audio_end|>` + each cleaned word encoded
//! standalone followed by two `<timestamp>` placeholders. An untied linear head
//! (`dec.classify_head.weight`, `[d, classify_num]`) scores each `<timestamp>` row in 80 ms
//! classes; `fix_timestamp_ms` repairs non-monotonic predictions via the longest non-decreasing
//! subsequence. Bounded windowing and chunked classification bound GPU memory, concurrent-speaker
//! tracks never flatten each other's overlaps, transcript text is never modified, and any window
//! error preserves the original timestamps.

use std::cell::Cell;

use super::encoder::{self, Encoder};
use super::lm::{self, Lm};
use super::{cpu, sinusoids};
use crate::ane::{Compute, Target};
use crate::cpu::gemm::{Linear as CpuLinear, gemm as cpu_gemm};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{ArenaSlot, Buffer, Epilogue, Gpu, Groups, Linear};
use crate::transformer::{self, rope_table};
use crate::whisper::frontend::{Frontend, HOP, N_FFT};
use crate::whisper::tokenizer::{self, Merges, Tokenizer};

pub(crate) const ALIGNER_ARCH: &str = "qwen3_forced_aligner";
/// The longest encoder chunk a file may set, in mel frames (30 s); Qwen3-ForcedAligner's are 100.
const MAX_CHUNK: usize = 3000;
/// Maximum `<timestamp>` rows classified per GPU pass (256 × 5056 × 4 B ≈ 5.2 MB logits).
const DEFAULT_TS_BATCH: usize = 256;
/// Default bounded alignment window duration (60 s keeps LM KV/activation VRAM modest).
const DEFAULT_MAX_WINDOW_MS: u32 = 60_000;
/// Default bounded prompt length per alignment window (audio rows + text + `<timestamp>` slots).
const DEFAULT_MAX_PROMPT_TOKENS: usize = 2048;
/// Default acoustic padding added around an uncertain word run inside a bounded window.
const DEFAULT_PAD_MS: u32 = 200;
/// Default max 20 ms frame RMS treated as pure digital silence (-100 dBFS, below 16-bit PCM LSB).
/// Set `AlignLimits::silence_rms` to `0.0` to disable silence gating.
const DEFAULT_SILENCE_RMS: f32 = 1e-5;
/// Frame length for energy gating (20 ms at 16 kHz).
const SILENCE_FRAME: usize = 320;

/// The 9 languages supported by the GGUF layout (ja/ko require external word segmenters).
const SUPPORTED_LANGUAGES: [&str; 9] = ["zh", "yue", "en", "de", "es", "fr", "it", "pt", "ru"];

/// Memory and window bounds for forced alignment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AlignLimits {
  pub max_window_ms: u32,
  pub max_prompt_tokens: usize,
  pub pad_ms: u32,
  pub max_ts_batch: usize,
  /// Skip alignment when every 20 ms frame's RMS is at or below this threshold (`0.0` disables).
  pub silence_rms: f32,
}

impl Default for AlignLimits {
  fn default() -> Self {
    Self {
      max_window_ms: DEFAULT_MAX_WINDOW_MS,
      max_prompt_tokens: DEFAULT_MAX_PROMPT_TOKENS,
      pad_ms: DEFAULT_PAD_MS,
      max_ts_batch: DEFAULT_TS_BATCH,
      silence_rms: DEFAULT_SILENCE_RMS,
    }
  }
}

impl AlignLimits {
  fn check(&self) -> Result<()> {
    if self.max_window_ms == 0 {
      bail!("aligner max_window_ms must be > 0");
    }
    if self.max_prompt_tokens < 3 {
      bail!("aligner max_prompt_tokens must be >= 3, got {}", self.max_prompt_tokens);
    }
    if self.max_ts_batch == 0 {
      bail!("aligner max_ts_batch must be > 0");
    }
    if !self.silence_rms.is_finite() || self.silence_rms < 0.0 {
      bail!("aligner silence_rms must be finite and >= 0.0, got {}", self.silence_rms);
    }
    Ok(())
  }
}

/// Raw aligned unit emitted by [`ForcedAligner::align_window`].
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WordSpan {
  pub word: String,
  pub start_ms: u32,
  pub end_ms: u32,
}

/// Caller word record refined in place without ever changing `text` or `speaker`.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TimedWord {
  pub text: String,
  pub start_ms: u32,
  pub end_ms: u32,
  pub speaker: Option<u32>,
}

/// One bounded alignment window covering a subset of `TimedWord` indices from one speaker track.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AlignWindow {
  pub start_ms: u32,
  pub end_ms: u32,
  pub word_indices: Vec<usize>,
  /// Flattened cleaned units paired with each word's slice inside `units`.
  pub units: Vec<String>,
  pub unit_ranges: Vec<std::ops::Range<usize>>,
}

struct OnGpu {
  encoder: Encoder,
  lm: Lm,
  embed: CpuLinear,
  classify_head: Linear,
  arena: ArenaSlot<Arena>,
}

struct OnCpu {
  encoder: cpu::Encoder,
  lm: cpu::Lm,
  classify_head: CpuLinear,
}

struct Arena {
  enc: encoder::Buffers,
  enc_pos: Buffer,
  lm: lm::Buffers,
  ts_x: Buffer,
  ts_y: Buffer,
  ts_logits: Buffer,
  ts_cap: usize,
  ts_out: Buffer,
  ts_read: Buffer,
  embed_row: Vec<f32>,
  embed_suffix: Vec<f32>,
  pos_copies: Vec<(usize, usize, usize)>,
  forward_groups: Groups,
  classify_groups: Groups,
}

pub(crate) struct ForcedAligner {
  frontend: Frontend,
  #[cfg(test)]
  tok: Tokenizer,
  merges: Merges,
  languages: Vec<String>,
  audio_start: u32,
  audio_end: u32,
  timestamp_id: u32,
  classify_num: usize,
  segment_ms: u32,
  context: usize,
  enc: encoder::Config,
  positions: Vec<f32>,
  theta: f32,
  hd: usize,
  backend: Compute<OnGpu, OnCpu>,
}

struct Forward<'a> {
  mel: &'a [f32],
  chunks: usize,
  t_enc: usize,
  suffix: &'a [u32],
  ts_rows: &'a [usize],
  max_ts_batch: usize,
}

impl ForcedAligner {
  pub(crate) fn load(g: &Gguf, target: Target) -> Result<Self> {
    g.check("general.architecture", &[ALIGNER_ARCH])?;
    let key = |name: &str| format!("stt.{ALIGNER_ARCH}.{name}");
    let u = |name: &str| g.get::<u32>(&key(name)).map(|v| v as usize);
    for (name, want) in [
      ("stt.frontend.type", "mel"),
      ("stt.frontend.window", "hann_periodic"),
      ("stt.frontend.normalize", "per_utterance"),
      ("stt.frontend.pad_mode", "reflect"),
      ("stt.frontend.mel_norm", "slaney"),
      ("stt.qwen3_forced_aligner.encoder.activation", "gelu"),
      ("stt.qwen3_forced_aligner.decoder.hidden_act", "silu"),
    ] {
      g.check(name, &[want])?;
    }
    for (name, want) in [
      ("stt.frontend.sample_rate", 16000),
      ("stt.frontend.n_fft", N_FFT),
      ("stt.frontend.win_length", N_FFT),
      ("stt.frontend.hop_length", HOP),
    ] {
      g.check(name, &[want as u32])?;
    }
    g.check(&key("decoder.tie_word_embeddings"), &[false])?;
    g.check("stt.frontend.center", &[true])?;

    let classify_num = u("classify_num")?;
    let segment_ms = g.get::<u32>(&key("timestamp_segment_time_ms"))?;
    if classify_num == 0 || segment_ms == 0 {
      bail!("invalid aligner head metadata: classify_num={classify_num}, segment_ms={segment_ms}");
    }

    let mels = u("encoder.num_mel_bins")?;
    let (d, heads) = (u("encoder.d_model")?, u("encoder.n_heads")?);
    let blocks = transformer::Config {
      d,
      heads,
      layers: u("encoder.n_layers")?,
      d_ff: u("encoder.ffn_dim")?,
      bias: true,
      position: transformer::Position::Learned,
      ffn: transformer::Ffn::Gelu,
      kv_heads: heads,
      norm: transformer::Norm::Layer,
    };
    let width = u("decoder.hidden_size")?;
    let enc = encoder::Config {
      mels,
      chunk: 2 * u("encoder.n_window")?,
      ch: u("encoder.downsample_hidden")?,
      out: width,
    };
    let hd = d / heads.max(1);
    if d == 0
      || hd * heads != d
      || hd > 64
      || !hd.is_multiple_of(8)
      || !enc.ch.is_multiple_of(32)
      || u("encoder.output_dim")? != width
      || g.get::<u32>("stt.frontend.num_mels")? as usize != mels
    {
      bail!("unsupported encoder shape: d_model {d}, {heads} heads, {} channels", enc.ch);
    }
    if !(2..=MAX_CHUNK).contains(&enc.chunk) {
      bail!("{}: {} mel frames a chunk, not 2 to {MAX_CHUNK}", key("encoder.n_window"), enc.chunk);
    }
    let lm_cfg = lm::Config {
      d: width,
      heads: u("decoder.n_heads")?,
      kv_heads: u("decoder.n_kv_heads")?,
      hd: u("decoder.head_dim")?,
      layers: u("decoder.n_layers")?,
      d_ff: u("decoder.intermediate_size")?,
      eps: g.get::<f32>(&key("decoder.rms_norm_eps"))?,
      rope_first: false,
      qk_norm: true,
    };
    lm_cfg.check()?;
    let theta = g.get::<f32>(&key("decoder.rope_theta"))?;
    let context = u("decoder.max_position_embeddings")?;
    if context < 3 {
      bail!("decoder.max_position_embeddings must be >= 3, got {context}");
    }

    let tok = Tokenizer::new(g)?;
    let vocab = u("decoder.vocab_size")?;
    if tok.len() != vocab {
      bail!("vocabulary of {} tokens, decoder.vocab_size {vocab}", tok.len());
    }
    let audio_start = g.get::<u32>(&key("audio_start_token_id"))?;
    let audio_end = g.get::<u32>(&key("audio_end_token_id"))?;
    let audio_pad = g.get::<u32>(&key("audio_token_id"))?;
    let timestamp_id = g.get::<u32>(&key("timestamp_token_id"))?;
    if [audio_start, audio_end, audio_pad, timestamp_id].iter().any(|&id| id as usize >= vocab) {
      bail!("aligner special token id out of vocabulary ({vocab})");
    }
    if tok.find("<timestamp>") != Some(timestamp_id as usize) {
      bail!("<timestamp> vocab id does not match timestamp_token_id {timestamp_id}");
    }

    let listed = g.array::<&str>("general.languages")?;
    if listed.is_empty() {
      bail!("general.languages is empty");
    }
    if let Some(code) = listed.iter().find(|&&c| !SUPPORTED_LANGUAGES.contains(&c)) {
      bail!("general.languages has unsupported aligner language {code:?}");
    }
    let languages = listed.into_iter().map(str::to_string).collect();

    // Validate classify head shape once before loading backend weights.
    let head_tensor = g.tensor("dec.classify_head.weight", &[width, classify_num])?;
    let frontend = Frontend::new(g, mels, 0)?;
    let positions = sinusoids(d, encoder::Config::rows(enc.chunk));

    let gpu = |gpu: &Gpu| {
      let (encoder, lm, embed, classify_head) = std::thread::scope(|s| {
        let encoder = s.spawn(|| Encoder::load(gpu, g, enc, blocks));
        let embed = s.spawn(|| {
          CpuLinear::new(&[g.tensor("dec.token_embd.weight", &[width, vocab])?], Vec::new())
        });
        let classify_head = s.spawn(|| {
          gpu.linear(&[g.tensor("dec.classify_head.weight", &[width, classify_num])?], &[])
        });
        let lm = Lm::load_without_embed(gpu, g, lm_cfg, vocab);
        (encoder.join().unwrap(), lm, embed.join().unwrap(), classify_head.join().unwrap())
      });
      Ok(OnGpu {
        encoder: encoder?,
        lm: lm?,
        embed: embed?,
        classify_head: classify_head?,
        arena: ArenaSlot::new(),
      })
    };
    let cpu = || {
      Ok(OnCpu {
        encoder: cpu::Encoder::load(g, enc, blocks)?,
        lm: cpu::Lm::load(g, lm_cfg, vocab)?,
        classify_head: CpuLinear::new(&[head_tensor], Vec::new())?,
      })
    };
    let target = target.try_into()?;
    let (merges, backend) = std::thread::scope(|s| {
      let merges = s.spawn(|| Merges::new(g));
      let backend = Compute::new(target, gpu, cpu);
      (merges.join().unwrap(), backend)
    });
    Ok(Self {
      frontend,
      #[cfg(test)]
      tok,
      merges: merges?,
      languages,
      audio_start,
      audio_end,
      timestamp_id,
      classify_num,
      segment_ms,
      context,
      enc,
      positions,
      theta,
      hd: lm_cfg.hd,
      backend: backend?,
    })
  }

  pub(crate) fn device(&self) -> &crate::Device {
    self.backend.device()
  }

  pub(crate) fn representable_ms(&self) -> u32 {
    (self.classify_num as u64).saturating_mul(self.segment_ms as u64).min(u32::MAX as u64) as u32
  }

  /// Aligns `text` against `pcm` (16 kHz mono) in one bounded forward pass.
  #[cfg(test)]
  pub(crate) fn align_window(
    &self,
    pcm: &[f32],
    text: &str,
    language: &str,
    limits: &AlignLimits,
  ) -> Result<Vec<WordSpan>> {
    let words = split_align_words(text);
    if words.is_empty() {
      return Ok(Vec::new());
    }
    let times = self.align_units(pcm, &words, language, limits)?;
    Ok(
      words
        .into_iter()
        .zip(times)
        .map(|(word, (start_ms, end_ms))| WordSpan { word, start_ms, end_ms })
        .collect(),
    )
  }

  /// Aligns pre-split cleaned `units` against `pcm` (16 kHz mono) in one bounded pass.
  pub(crate) fn align_units(
    &self,
    pcm: &[f32],
    units: &[String],
    language: &str,
    limits: &AlignLimits,
  ) -> Result<Vec<(u32, u32)>> {
    limits.check()?;
    if !self.languages.iter().any(|l| l == language) {
      bail!("language {language:?} is not supported by this aligner");
    }
    if units.is_empty() {
      return Ok(Vec::new());
    }
    let audio_ms = (pcm.len() as u64) * 1000 / 16_000;
    let max_ms = limits.max_window_ms.min(self.representable_ms()) as u64;
    if audio_ms > max_ms {
      bail!("aligner audio length {audio_ms} ms exceeds bounded limit {max_ms} ms");
    }
    if is_silent(pcm, limits.silence_rms) {
      return Ok(Vec::new());
    }
    let mut mel = self.frontend.compute(pcm);
    let c = &self.enc;
    let frames = mel.len() / c.mels;
    if frames == 0 {
      bail!("audio too short for alignment ({} samples)", pcm.len());
    }
    let chunks = frames.div_ceil(c.chunk);
    let last = frames - (chunks - 1) * c.chunk;
    let t_enc = (chunks - 1) * encoder::Config::rows(c.chunk) + encoder::Config::rows(last);
    let (suffix, ts_rows) =
      build_align_tokens(self.audio_end, self.timestamp_id, t_enc, units, |w| {
        self.merges.encode(w)
      })?;
    let prompt_len = 1 + t_enc + suffix.len();
    let max_prompt = limits.max_prompt_tokens.min(self.context);
    if prompt_len > max_prompt {
      bail!("aligner prompt length {prompt_len} exceeds bounded limit {max_prompt}");
    }
    mel.resize(chunks * c.chunk * c.mels, 0.0);

    let classes = match &self.backend {
      Compute::Gpu(b) => self.run_gpu(
        &b.0,
        &b.1,
        Forward {
          mel: &mel,
          chunks,
          t_enc,
          suffix: &suffix,
          ts_rows: &ts_rows,
          max_ts_batch: limits.max_ts_batch,
        },
      )?,
      Compute::Cpu(on) => self.run_cpu(on, &mel, t_enc, &suffix, &ts_rows, limits.max_ts_batch),
    };
    if classes.len() != units.len() * 2 {
      bail!("aligner returned {} timestamps for {} units", classes.len(), units.len());
    }
    let raw_ms: Vec<i64> = classes.iter().map(|&cls| cls as i64 * self.segment_ms as i64).collect();
    let fixed = fix_timestamp_ms(&raw_ms);
    let pairs = fixed
      .as_chunks::<2>()
      .0
      .iter()
      .map(|&[s, e]| {
        let s = s.max(0).min(u32::MAX as i64) as u32;
        let e = e.max(s as i64).min(u32::MAX as i64) as u32;
        (s, e)
      })
      .collect();
    Ok(pairs)
  }

  fn run_gpu(&self, gpu: &Gpu, on: &OnGpu, fwd: Forward<'_>) -> Result<Vec<u32>> {
    let Forward { mel, chunks, t_enc, suffix, ts_rows, max_ts_batch } = fwd;
    let s = suffix.len();
    let prompt_len = 1 + t_enc + s;
    let ts_cap = ts_rows.len().min(max_ts_batch).max(1);
    let head_w = on.classify_head.width();
    let d = on.lm.cfg.d;

    let held = Cell::new((0, 0, 0, 0));
    let mut arena = on.arena.get_or_rebuild(
      |a| {
        held.set((a.enc.chunks, a.lm.rows, a.lm.cols, a.ts_cap));
        a.enc.chunks >= chunks
          && a.lm.rows >= prompt_len
          && a.lm.cols >= prompt_len
          && a.ts_cap >= ts_cap
      },
      || {
        let (hc, hr, hcols, hts) = held.get();
        let chunks = chunks.max(hc);
        let rows = prompt_len.max(hr);
        let cols = prompt_len.next_multiple_of(256).max(hcols).min(self.context);
        let cap = ts_cap.max(hts);
        let table = rope_table(self.theta, self.hd, cols);
        let enc_pos = gpu.buffer(self.positions.len());
        gpu.write(&enc_pos, &self.positions);
        Arena {
          enc: on.encoder.buffers(gpu, chunks),
          enc_pos,
          lm: on.lm.prefill_buffers(gpu, rows, cols, &table),
          ts_x: gpu.buffer(cap * d),
          ts_y: gpu.buffer(cap * d),
          ts_logits: gpu.buffer(cap * head_w),
          ts_cap: cap,
          ts_out: gpu.buffer(cap),
          ts_read: gpu.readback(cap),
          embed_row: vec![0.0; d],
          embed_suffix: Vec::new(),
          pos_copies: Vec::new(),
          forward_groups: Groups::new(),
          classify_groups: Groups::new(),
        }
      },
    );
    let a = arena.as_mut().expect("the arena is built when missing");
    gpu.write(&a.enc.mel, mel);
    on.embed.row_into(self.audio_start as usize, &mut a.embed_row);
    gpu.write(&a.lm.x, &a.embed_row);
    a.embed_suffix.resize(s * d, 0.0);
    for (dst, &id) in a.embed_suffix.chunks_exact_mut(d).zip(suffix) {
      on.embed.row_into(id as usize, dst);
    }
    gpu.write_at(&a.lm.x, (1 + t_enc) * d, &a.embed_suffix);

    let enc_rows = encoder::Config::rows(self.enc.chunk);
    a.pos_copies.clear();
    a.pos_copies.extend((0..chunks).map(|k| (0, k * enc_rows, enc_rows)));
    let (first_ts, rest_ts) = ts_rows.split_at(ts_rows.len().min(max_ts_batch));

    let Arena {
      enc,
      enc_pos,
      lm,
      ts_x,
      ts_y,
      ts_logits,
      ts_out,
      ts_read,
      pos_copies,
      forward_groups,
      classify_groups,
      ..
    } = a;
    let enc_d = on.encoder.blocks.cfg.d;
    let first = gpu.run(forward_groups, ts_out, ts_read, first_ts.len(), |pass| {
      pass.copy_rows(enc_pos, &enc.t.x, pos_copies, enc_d);
      on.encoder.record(pass, enc, chunks, t_enc, &lm.y);
      pass.flatten(&lm.y, (&lm.x, 1), t_enc, 1, d);
      on.lm.record_rows(pass, lm, prompt_len, 0);
      on.lm.record_classify(
        pass,
        lm,
        (first_ts, ts_x, ts_y, ts_logits),
        &on.classify_head,
        self.classify_num,
        ts_out,
      );
    })?;

    let mut classes = Vec::with_capacity(ts_rows.len());
    classes.extend(first.iter().map(|x| x.to_bits()));
    for chunk in rest_ts.chunks(max_ts_batch) {
      let got = gpu.run(classify_groups, ts_out, ts_read, chunk.len(), |pass| {
        on.lm.record_classify(
          pass,
          lm,
          (chunk, ts_x, ts_y, ts_logits),
          &on.classify_head,
          self.classify_num,
          ts_out,
        );
      })?;
      classes.extend(got.iter().map(|x| x.to_bits()));
    }
    Ok(classes)
  }

  fn run_cpu(
    &self,
    on: &OnCpu,
    mel: &[f32],
    t_enc: usize,
    suffix: &[u32],
    ts_rows: &[usize],
    max_ts_batch: usize,
  ) -> Vec<u32> {
    let prompt_len = 1 + t_enc + suffix.len();
    let d = on.classify_head.k;
    let enc = on.encoder.run(mel, &self.positions, t_enc);
    let table = rope_table(self.theta, self.hd, prompt_len);
    let mut cache = on.lm.prefill_cache(prompt_len);
    let mut x = vec![0.0; prompt_len * d];
    on.lm.embed_slice_into(&[self.audio_start], &mut x[..d]);
    x[d..(1 + t_enc) * d].copy_from_slice(&enc);
    on.lm.embed_slice_into(suffix, &mut x[(1 + t_enc) * d..]);
    let hidden = on.lm.rows_norm_at(&mut cache, x, 0, &table, ts_rows);
    let n = self.classify_num;
    let mut classes = Vec::with_capacity(ts_rows.len());
    let mut logits = Vec::new();
    for chunk in hidden.chunks(max_ts_batch * d) {
      let rows = chunk.len() / d;
      logits.resize(rows * n, 0.0);
      cpu_gemm(chunk, &on.classify_head, &mut logits, rows, Epilogue::Bias);
      for row in logits.chunks_exact(n) {
        let best = (0..n).fold(0usize, |best, i| if row[i] > row[best] { i } else { best });
        classes.push(best as u32);
      }
    }
    classes
  }

  #[cfg(test)]
  pub(crate) fn vocab_len(&self) -> usize {
    self.tok.len()
  }
}

/// Returns true when `threshold_rms > 0.0` and every 20 ms frame (including any trailing partial
/// frame) has RMS energy `<= threshold_rms`. Exits on the first non-silent or non-finite frame.
fn is_silent(pcm: &[f32], threshold_rms: f32) -> bool {
  if threshold_rms <= 0.0 {
    return false;
  }
  let thr_sq = (threshold_rms as f64) * (threshold_rms as f64);
  for frame in pcm.chunks(SILENCE_FRAME) {
    let sum_sq = frame.iter().fold(0.0f64, |acc, &x| acc + (x as f64) * (x as f64));
    if !sum_sq.is_finite() || sum_sq > thr_sq * frame.len() as f64 {
      return false;
    }
  }
  true
}

/// CJK Unified Ideographs ranges matching `Qwen3ForceAlignProcessor.is_cjk_char`.
#[cfg(test)]
fn is_cjk_char(c: char) -> bool {
  let k = c as u32;
  matches!(
    k,
    0x4E00..=0x9FFF
      | 0x3400..=0x4DBF
      | 0x20000..=0x2A6DF
      | 0x2A700..=0x2B73F
      | 0x2B740..=0x2B81F
      | 0x2B820..=0x2CEAF
      | 0xF900..=0xFAFF
  )
}

/// Keeps Unicode letters (`\p{L}`), numbers (`\p{N}`), and ASCII apostrophe (`'`).
fn is_kept_char(c: char) -> bool {
  c == '\'' || tokenizer::is_letter(c) || c.is_numeric()
}

/// Normalizes one caller-supplied whitespace-delimited token into a single aligner unit.
pub(crate) fn normalize_token(token: &str) -> String {
  token.chars().filter(|&c| is_kept_char(c)).collect()
}

/// Splits transcript text into Qwen3-ForcedAligner word units: whitespace split, clean punctuation
/// without breaking hyphenated words, and explode CJK ideographs one character per unit.
#[cfg(test)]
fn split_align_words(text: &str) -> Vec<String> {
  let mut words = Vec::new();
  for seg in text.split_whitespace() {
    let mut run = String::new();
    for ch in seg.chars().filter(|&c| is_kept_char(c)) {
      if is_cjk_char(ch) {
        if !run.is_empty() {
          words.push(std::mem::take(&mut run));
        }
        words.push(ch.to_string());
      } else {
        run.push(ch);
      }
    }
    if !run.is_empty() {
      words.push(run);
    }
  }
  words
}

/// Assembles `[<|audio_end|>, word_0..., <timestamp>, <timestamp>, ...]` and the global row index
/// of every `<timestamp>` slot (after row 0 `<|audio_start|>` and `t_enc` audio rows).
fn build_align_tokens(
  audio_end: u32,
  timestamp_id: u32,
  t_enc: usize,
  words: &[String],
  encode: impl Fn(&str) -> Vec<u32>,
) -> Result<(Vec<u32>, Vec<usize>)> {
  if words.is_empty() || t_enc == 0 {
    bail!("aligner needs at least one word and one audio frame");
  }
  let mut suffix = Vec::with_capacity(1 + words.len() * 4);
  let mut ts_rows = Vec::with_capacity(words.len() * 2);
  suffix.push(audio_end);
  let base = 1 + t_enc;
  for (i, w) in words.iter().enumerate() {
    let ids = encode(w);
    if ids.is_empty() {
      bail!("aligner word at index {i} encoded to zero tokens");
    }
    suffix.extend(ids);
    ts_rows.push(base + suffix.len());
    suffix.push(timestamp_id);
    ts_rows.push(base + suffix.len());
    suffix.push(timestamp_id);
  }
  Ok((suffix, ts_rows))
}

/// Exact port of `Qwen3ForceAlignProcessor.fix_timestamp()`: takes the longest non-decreasing
/// subsequence (earliest-index tie-break), snaps anomaly runs of length <= 2 to the nearer normal
/// value by index distance (ties toward the left), linearly interpolates longer flanked runs in
/// f64, constant-fills single-sided runs, and truncates toward zero.
fn fix_timestamp_ms(raw_ms: &[i64]) -> Vec<i64> {
  let n = raw_ms.len();
  if n == 0 || raw_ms.windows(2).all(|w| w[0] <= w[1]) {
    return raw_ms.to_vec();
  }
  let mut dp = vec![1usize; n];
  let mut parent: Vec<Option<usize>> = vec![None; n];
  for i in 1..n {
    for j in 0..i {
      if raw_ms[j] <= raw_ms[i] && dp[j] + 1 > dp[i] {
        dp[i] = dp[j] + 1;
        parent[i] = Some(j);
      }
    }
  }
  let max_len = dp.iter().copied().max().unwrap_or(1);
  let mut cur = dp.iter().position(|&v| v == max_len);
  let mut is_normal = vec![false; n];
  while let Some(idx) = cur {
    is_normal[idx] = true;
    cur = parent[idx];
  }

  let mut out: Vec<f64> = raw_ms.iter().map(|&v| v as f64).collect();
  let mut start = 0;
  while start < n {
    if is_normal[start] {
      start += 1;
      continue;
    }
    let mut end = start;
    while end < n && !is_normal[end] {
      end += 1;
    }
    let count = end - start;
    let left = (0..start).rev().find(|&k| is_normal[k]).map(|k| out[k]);
    let right = (end..n).find(|&k| is_normal[k]).map(|k| out[k]);
    if count <= 2 {
      for (pos, slot) in out.iter_mut().enumerate().take(end).skip(start) {
        *slot = match (left, right) {
          (Some(l), Some(_)) if pos - (start - 1) <= end - pos => l,
          (Some(_), Some(r)) => r,
          (Some(l), None) => l,
          (None, Some(r)) => r,
          (None, None) => *slot,
        };
      }
    } else if let (Some(l), Some(r)) = (left, right) {
      let step = (r - l) / (count + 1) as f64;
      for (k, slot) in out[start..end].iter_mut().enumerate() {
        *slot = l + step * (k + 1) as f64;
      }
    } else if let Some(l) = left {
      out[start..end].fill(l);
    } else if let Some(r) = right {
      out[start..end].fill(r);
    }
    start = end;
  }
  out.into_iter().map(|v| v as i64).collect()
}

/// Conservative upper bound on prompt tokens for a window before running BPE: 1 start + audio rows
/// (`ceil(ms / 80) + 13` padding margin) + 1 end + per-word bytes + 2 timestamp slots per word.
#[cfg(test)]
fn estimate_prompt_tokens(window_ms: u32, unit_bytes: usize, unit_count: usize) -> usize {
  let audio_rows = (window_ms as usize).div_ceil(80) + 13;
  2 + audio_rows + unit_bytes + 2 * unit_count
}

/// Groups uncertain word indices into bounded windows separated by speaker track so overlapping
/// concurrent speakers are never forced into one monotonic pass.
#[cfg(test)]
fn plan_windows(
  words: &[TimedWord],
  uncertain: &[bool],
  audio_duration_ms: u32,
  limits: &AlignLimits,
) -> Vec<AlignWindow> {
  if words.is_empty() || audio_duration_ms == 0 || limits.max_window_ms == 0 {
    return Vec::new();
  }
  struct Track {
    speaker: Option<u32>,
    items: Vec<(usize, Vec<String>)>,
  }
  // Group candidate indices by speaker id preserving encounter order; words with empty cleaned
  // units (pure punctuation) are skipped so their original timings remain intact.
  let mut tracks: Vec<Track> = Vec::new();
  for (idx, word) in words.iter().enumerate() {
    if !uncertain.get(idx).copied().unwrap_or(false) {
      continue;
    }
    let units = split_align_words(&word.text);
    if units.is_empty() {
      continue;
    }
    match tracks.iter_mut().find(|t| t.speaker == word.speaker) {
      Some(track) => track.items.push((idx, units)),
      None => tracks.push(Track { speaker: word.speaker, items: vec![(idx, units)] }),
    }
  }

  let mut windows = Vec::new();
  for track in tracks {
    let items = track.items;
    let mut cur_indices: Vec<usize> = Vec::new();
    let mut cur_units = Vec::new();
    let mut cur_ranges = Vec::new();
    let mut cur_bytes = 0usize;
    let mut cur_start = 0u32;
    let mut cur_end = 0u32;

    let flush = |windows: &mut Vec<AlignWindow>,
                 indices: &mut Vec<usize>,
                 units: &mut Vec<String>,
                 ranges: &mut Vec<std::ops::Range<usize>>,
                 start: u32,
                 end: u32| {
      if indices.is_empty() {
        return;
      }
      windows.push(AlignWindow {
        start_ms: start,
        end_ms: end,
        word_indices: std::mem::take(indices),
        units: std::mem::take(units),
        unit_ranges: std::mem::take(ranges),
      });
    };

    for (idx, units) in items {
      let w = &words[idx];
      let clamped_start = w.start_ms.min(audio_duration_ms);
      let clamped_end = w.end_ms.max(w.start_ms).min(audio_duration_ms);
      let win_start = clamped_start.saturating_sub(limits.pad_ms);
      let win_end = clamped_end.saturating_add(limits.pad_ms).min(audio_duration_ms);
      let unit_bytes: usize = units.iter().map(String::len).sum();
      let unit_count = units.len();

      let next_start = if cur_indices.is_empty() { win_start } else { cur_start.min(win_start) };
      let next_end = if cur_indices.is_empty() { win_end } else { cur_end.max(win_end) };
      let next_dur = next_end.saturating_sub(next_start);
      let next_tokens =
        estimate_prompt_tokens(next_dur, cur_bytes + unit_bytes, cur_units.len() + unit_count);
      // Split on overlap within the same track (e.g. untagged concurrent speakers) so monotonic
      // repair never collapses an intentional overlap.
      let overlaps_prev =
        !cur_indices.is_empty() && clamped_start < words[*cur_indices.last().unwrap()].end_ms;
      let fits = next_dur <= limits.max_window_ms && next_tokens <= limits.max_prompt_tokens;

      if !cur_indices.is_empty() && (overlaps_prev || !fits) {
        flush(&mut windows, &mut cur_indices, &mut cur_units, &mut cur_ranges, cur_start, cur_end);
        cur_bytes = 0;
        cur_start = win_start;
        cur_end = win_end;
      } else {
        cur_start = next_start;
        cur_end = next_end;
      }

      // Skip a single word whose padded span alone cannot fit the hard window bounds.
      let single_dur = cur_end.saturating_sub(cur_start);
      let single_tokens = estimate_prompt_tokens(single_dur, unit_bytes, unit_count);
      if cur_indices.is_empty()
        && (single_dur == 0
          || single_dur > limits.max_window_ms
          || single_tokens > limits.max_prompt_tokens)
      {
        continue;
      }
      let r0 = cur_units.len();
      cur_units.extend(units);
      cur_ranges.push(r0..cur_units.len());
      cur_indices.push(idx);
      cur_bytes += unit_bytes;
    }
    flush(&mut windows, &mut cur_indices, &mut cur_units, &mut cur_ranges, cur_start, cur_end);
  }
  windows
}

/// Optional boundary refinement over `words`: keeps original `text`, `speaker`, and non-uncertain
/// words untouched, runs `align_fn(window_pcm, &window.units)` on each bounded window, clamps
/// returned timestamps to `[window.start_ms, window.end_ms]`, and retains original timings on any
/// error, count mismatch, or invalid/empty span.
#[cfg(test)]
fn refine_words(
  pcm: &[f32],
  words: &[TimedWord],
  uncertain: &[bool],
  limits: &AlignLimits,
  mut align_fn: impl FnMut(&[f32], &[String]) -> Result<Vec<(u32, u32)>>,
) -> Vec<TimedWord> {
  let mut out = words.to_vec();
  if limits.check().is_err() || pcm.is_empty() || words.is_empty() {
    return out;
  }
  let audio_duration_ms = ((pcm.len() as u64) * 1000 / 16_000).min(u32::MAX as u64) as u32;
  let windows = plan_windows(words, uncertain, audio_duration_ms, limits);
  for win in windows {
    let s_idx = (win.start_ms as u64 * 16) as usize;
    let e_idx = ((win.end_ms as u64 * 16) as usize).min(pcm.len());
    if e_idx <= s_idx {
      continue;
    }
    let window_len = win.end_ms.saturating_sub(win.start_ms);
    let Ok(aligned) = align_fn(&pcm[s_idx..e_idx], &win.units) else {
      continue;
    };
    if aligned.len() != win.units.len() || aligned.iter().any(|&(s, e)| s > e) {
      continue;
    }
    // Reject predictions that fall entirely beyond the window duration (e.g. runaway silence).
    if aligned.iter().all(|&(s, _)| s > window_len) {
      continue;
    }
    for (&word_idx, range) in win.word_indices.iter().zip(&win.unit_ranges) {
      if range.is_empty() {
        continue;
      }
      let rel_s = aligned[range.start].0.min(window_len);
      let rel_e = aligned[range.end - 1].1.min(window_len).max(rel_s);
      out[word_idx].start_ms = win.start_ms.saturating_add(rel_s).min(audio_duration_ms);
      out[word_idx].end_ms = win.start_ms.saturating_add(rel_e).min(audio_duration_ms);
    }
  }
  out
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::gguf::tests::{Builder, parse};

  fn word(text: &str, start_ms: u32, end_ms: u32, speaker: Option<u32>) -> TimedWord {
    TimedWord { text: text.to_string(), start_ms, end_ms, speaker }
  }

  fn minimal_aligner_gguf(
    tie_embd: bool,
    timestamp_id: u32,
    langs: &[&str],
    classify_num: u32,
    head_cols: usize,
  ) -> Vec<u8> {
    let mut b = Builder::default()
      .str("general.architecture", ALIGNER_ARCH)
      .strs("general.languages", langs)
      .str("stt.frontend.type", "mel")
      .str("stt.frontend.window", "hann_periodic")
      .str("stt.frontend.normalize", "per_utterance")
      .str("stt.frontend.pad_mode", "reflect")
      .str("stt.frontend.mel_norm", "slaney")
      .bool("stt.frontend.center", true)
      .u32("stt.frontend.sample_rate", 16_000)
      .u32("stt.frontend.n_fft", N_FFT as u32)
      .u32("stt.frontend.win_length", N_FFT as u32)
      .u32("stt.frontend.hop_length", HOP as u32)
      .u32("stt.frontend.num_mels", 128)
      .str("stt.qwen3_forced_aligner.encoder.activation", "gelu")
      .str("stt.qwen3_forced_aligner.decoder.hidden_act", "silu")
      .bool("stt.qwen3_forced_aligner.decoder.tie_word_embeddings", tie_embd)
      .u32("stt.qwen3_forced_aligner.classify_num", classify_num)
      .u32("stt.qwen3_forced_aligner.timestamp_segment_time_ms", 80)
      .u32("stt.qwen3_forced_aligner.encoder.num_mel_bins", 128)
      .u32("stt.qwen3_forced_aligner.encoder.d_model", 64)
      .u32("stt.qwen3_forced_aligner.encoder.n_heads", 8)
      .u32("stt.qwen3_forced_aligner.encoder.n_layers", 1)
      .u32("stt.qwen3_forced_aligner.encoder.ffn_dim", 128)
      .u32("stt.qwen3_forced_aligner.encoder.n_window", 50)
      .u32("stt.qwen3_forced_aligner.encoder.downsample_hidden", 32)
      .u32("stt.qwen3_forced_aligner.encoder.output_dim", 64)
      .u32("stt.qwen3_forced_aligner.decoder.hidden_size", 64)
      .u32("stt.qwen3_forced_aligner.decoder.n_heads", 2)
      .u32("stt.qwen3_forced_aligner.decoder.n_kv_heads", 2)
      .u32("stt.qwen3_forced_aligner.decoder.head_dim", 32)
      .u32("stt.qwen3_forced_aligner.decoder.n_layers", 1)
      .u32("stt.qwen3_forced_aligner.decoder.intermediate_size", 128)
      .f32("stt.qwen3_forced_aligner.decoder.rms_norm_eps", 1e-6)
      .f32("stt.qwen3_forced_aligner.decoder.rope_theta", 1_000_000.0)
      .u32("stt.qwen3_forced_aligner.decoder.max_position_embeddings", 8192)
      .u32("stt.qwen3_forced_aligner.decoder.vocab_size", 4)
      .u32("stt.qwen3_forced_aligner.audio_start_token_id", 0)
      .u32("stt.qwen3_forced_aligner.audio_end_token_id", 1)
      .u32("stt.qwen3_forced_aligner.audio_token_id", 2)
      .u32("stt.qwen3_forced_aligner.timestamp_token_id", timestamp_id)
      .str("tokenizer.ggml.model", "gpt2")
      .strs(
        "tokenizer.ggml.tokens",
        &["<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<timestamp>"],
      )
      .tensor("dec.classify_head.weight", &[64, head_cols]);
    b = b.tensor("frontend.window", &[N_FFT]).tensor("frontend.mel_filterbank", &[201, 128]);
    b.build()
  }

  #[test]
  fn split_words_handles_punctuation_apostrophes_and_cjk() {
    assert_eq!(
      split_align_words("Hello, world! 50-minute don't ..."),
      ["Hello", "world", "50minute", "don't",]
    );
    assert_eq!(split_align_words("你好world世界！"), ["你", "好", "world", "世", "界"]);
    assert!(split_align_words("... — ?!").is_empty());
  }

  #[test]
  fn build_tokens_places_two_timestamp_slots_per_word() {
    let words = vec!["one".to_string(), "two".to_string()];
    let (suffix, ts) = build_align_tokens(151670, 151705, 13, &words, |w| match w {
      "one" => vec![10, 11],
      "two" => vec![20],
      _ => Vec::new(),
    })
    .unwrap();
    // Row 0 is <|audio_start|>, rows 1..14 are audio, row 14 is <|audio_end|>.
    assert_eq!(suffix, [151670, 10, 11, 151705, 151705, 20, 151705, 151705]);
    assert_eq!(ts, [17, 18, 20, 21]);
    assert!(build_align_tokens(151670, 151705, 0, &words, |_| vec![1]).is_err());
    assert!(build_align_tokens(151670, 151705, 13, &words, |_| Vec::new()).is_err());
  }

  #[test]
  fn fix_timestamp_repairs_monotonicity_insertions_and_edges() {
    assert!(fix_timestamp_ms(&[]).is_empty());
    assert_eq!(fix_timestamp_ms(&[80, 160, 160, 320]), [80, 160, 160, 320]);
    // Single dip (insertion glitch): ties break toward left neighbor.
    assert_eq!(fix_timestamp_ms(&[1000, 1200, 400, 1600]), [1000, 1200, 1200, 1600]);
    // Leading anomaly (length 1) snaps to right neighbor.
    assert_eq!(fix_timestamp_ms(&[1000, 500, 600, 700, 2000]), [500, 500, 600, 700, 2000]);
    // Trailing run of length 2 snaps to left neighbor.
    assert_eq!(fix_timestamp_ms(&[100, 200, 300, 50, 40]), [100, 200, 300, 300, 300]);
    // Longer flanked run (length 3) interpolates linearly in f64 and truncates toward zero.
    assert_eq!(
      fix_timestamp_ms(&[1000, 1100, 1200, 500, 400, 300, 2000, 2100, 2200]),
      [1000, 1100, 1200, 1400, 1600, 1800, 2000, 2100, 2200]
    );
    // Non-divisible step truncates toward zero: step = 100 / 4 = 25 -> 125, 150, 175; 101 / 4 =
    // 25.25.
    assert_eq!(
      fix_timestamp_ms(&[0, 100, 100, 100, 50, 40, 30, 201, 201, 201, 201]),
      [0, 100, 100, 100, 125, 150, 175, 201, 201, 201, 201]
    );
  }

  #[test]
  fn refine_preserves_text_and_handles_missing_insertions_silence_clipped_and_errors() {
    let pcm = vec![0.0f32; 16_000 * 4];
    let orig = vec![
      word("Hello,", 100, 400, Some(0)),
      word("—", 400, 450, Some(0)),
      word("50-minute", 500, 900, Some(0)),
      word("你好", 1000, 1400, Some(0)),
    ];
    let uncertain = vec![true, true, true, true];
    let limits = AlignLimits {
      max_window_ms: 5_000,
      max_prompt_tokens: 512,
      pad_ms: 100,
      max_ts_batch: 8,
      silence_rms: 0.0,
    };

    // Normal refinement maps cleaned units back without changing original text or punctuation-only
    // word.
    let refined = refine_words(&pcm, &orig, &uncertain, &limits, |_, units| {
      assert_eq!(units, ["Hello", "50minute", "你", "好"]);
      Ok(vec![(120, 360), (480, 880), (1040, 1200), (1200, 1440)])
    });
    assert_eq!(
      refined.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(),
      ["Hello,", "—", "50-minute", "你好"]
    );
    assert_eq!((refined[0].start_ms, refined[0].end_ms), (120, 360));
    assert_eq!((refined[1].start_ms, refined[1].end_ms), (400, 450)); // punctuation kept verbatim
    assert_eq!((refined[2].start_ms, refined[2].end_ms), (480, 880));
    assert_eq!((refined[3].start_ms, refined[3].end_ms), (1040, 1440));

    // Failure keeps original timing and text.
    let failed = refine_words(&pcm, &orig, &uncertain, &limits, |_, _| bail!("simulated failure"));
    assert_eq!(failed, orig);

    // Mismatched timestamp count (insertion / missing word) keeps original timing and text.
    let mismatch = refine_words(&pcm, &orig, &uncertain, &limits, |_, _| Ok(vec![(0, 80)]));
    assert_eq!(mismatch, orig);

    // Runaway silence prediction entirely past window duration retains original timing.
    let silence_runaway = refine_words(&pcm, &orig, &uncertain, &limits, |_, units| {
      Ok(vec![(99_000, 99_080); units.len()])
    });
    assert_eq!(silence_runaway, orig);

    // Clipped edges clamp cleanly to [window_start, window_end].
    let edge_words = vec![word("Clip", 0, 200, Some(0)), word("end", 3800, 4000, Some(0))];
    let clipped = refine_words(&pcm, &edge_words, &[true, true], &limits, |slice, units| {
      assert_eq!(units.len(), 2);
      let dur = (slice.len() * 1000 / 16_000) as u32;
      Ok(vec![(0, 160), (dur + 80, dur + 240)])
    });
    assert_eq!((clipped[0].start_ms, clipped[0].end_ms), (0, 160));
    assert_eq!((clipped[1].start_ms, clipped[1].end_ms), (4000, 4000));
    assert_eq!(clipped[1].text, "end");
  }

  #[test]
  fn concurrent_speakers_preserve_overlapping_spans() {
    let pcm = vec![0.0f32; 16_000 * 5];
    let orig = vec![
      word("first", 1000, 2000, Some(0)),
      word("overlap", 1400, 2300, Some(1)),
      word("after", 2100, 2600, Some(0)),
    ];
    let limits = AlignLimits {
      max_window_ms: 5_000,
      max_prompt_tokens: 512,
      pad_ms: 100,
      max_ts_batch: 8,
      silence_rms: 0.0,
    };
    let mut calls = Vec::new();
    let refined = refine_words(&pcm, &orig, &[true, true, true], &limits, |_, units| {
      calls.push(units.to_vec());
      let refs: Vec<&str> = units.iter().map(String::as_str).collect();
      match refs.as_slice() {
        ["first", "after"] => Ok(vec![(160, 1080), (1200, 1680)]),
        ["overlap"] => Ok(vec![(80, 960)]),
        _ => bail!("unexpected window units {units:?}"),
      }
    });
    assert_eq!(calls.len(), 2);
    // Speaker 0 window starts at 900 ms; speaker 1 window starts at 1300 ms -> overlap preserved.
    assert_eq!((refined[0].start_ms, refined[0].end_ms), (1060, 1980));
    assert_eq!((refined[1].start_ms, refined[1].end_ms), (1380, 2260));
    assert_eq!((refined[2].start_ms, refined[2].end_ms), (2100, 2580));
    assert!(refined[1].start_ms < refined[0].end_ms);

    // Untagged overlapping words also split into separate windows instead of collapsing.
    let untagged = vec![word("a", 1000, 2000, None), word("b", 1500, 2500, None)];
    let wins = plan_windows(&untagged, &[true, true], 5_000, &limits);
    assert_eq!(wins.len(), 2);
  }

  #[test]
  fn bounded_windowing_splits_duration_and_token_budgets() {
    let words: Vec<TimedWord> =
      (0..6).map(|i| word("word", i * 1000, i * 1000 + 800, Some(0))).collect();
    let limits = AlignLimits {
      max_window_ms: 2_500,
      max_prompt_tokens: 512,
      pad_ms: 50,
      max_ts_batch: 4,
      silence_rms: 0.0,
    };
    let wins = plan_windows(&words, &[true; 6], 10_000, &limits);
    assert!(wins.len() >= 3);
    assert!(wins.iter().all(|w| w.end_ms - w.start_ms <= 2_500));
    let covered: Vec<usize> = wins.iter().flat_map(|w| w.word_indices.iter().copied()).collect();
    assert_eq!(covered, [0, 1, 2, 3, 4, 5]);

    let tight_tok = AlignLimits {
      max_window_ms: 60_000,
      max_prompt_tokens: 45,
      pad_ms: 0,
      max_ts_batch: 4,
      silence_rms: 0.0,
    };
    let wins = plan_windows(&words, &[true; 6], 10_000, &tight_tok);
    assert!(wins.len() > 1);
  }

  fn load_err(g: &Gguf) -> String {
    match ForcedAligner::load(g, Target::Cpu) {
      Ok(_) => panic!("expected load error"),
      Err(e) => e.to_string(),
    }
  }

  #[test]
  fn validates_metadata_and_rejects_bad_configs() {
    let tied = parse(minimal_aligner_gguf(true, 3, &["en"], 8, 8)).unwrap();
    assert!(load_err(&tied).contains("tie_word_embeddings"));

    let zero_cls = parse(minimal_aligner_gguf(false, 3, &["en"], 0, 8)).unwrap();
    assert!(load_err(&zero_cls).contains("classify_num"));

    let bad_ts = parse(minimal_aligner_gguf(false, 2, &["en"], 8, 8)).unwrap();
    assert!(load_err(&bad_ts).contains("<timestamp>"));

    let bad_lang = parse(minimal_aligner_gguf(false, 3, &["en", "ja"], 8, 8)).unwrap();
    assert!(load_err(&bad_lang).contains("ja"));

    let bad_head = parse(minimal_aligner_gguf(false, 3, &["en"], 8, 16)).unwrap();
    assert!(load_err(&bad_head).contains("classify_head"));

    assert!(AlignLimits { max_window_ms: 0, ..AlignLimits::default() }.check().is_err());
    assert!(AlignLimits { max_prompt_tokens: 2, ..AlignLimits::default() }.check().is_err());
    assert!(AlignLimits { max_ts_batch: 0, ..AlignLimits::default() }.check().is_err());
    assert!(AlignLimits { silence_rms: -0.1, ..AlignLimits::default() }.check().is_err());
    assert!(AlignLimits { silence_rms: f32::NAN, ..AlignLimits::default() }.check().is_err());
    assert!(AlignLimits { silence_rms: 0.0, ..AlignLimits::default() }.check().is_ok());
  }

  #[test]
  fn silence_gate_skips_silence_and_keeps_quiet_speech() {
    let zeros = vec![0.0f32; 16_000 * 8];
    assert!(is_silent(&zeros, DEFAULT_SILENCE_RMS));
    assert!(!is_silent(&zeros, 0.0));

    // Sub-LSB digital noise below -100 dBFS stays silent under default gate.
    let sub_lsb: Vec<f32> = (0..16_000).map(|i| if i % 2 == 0 { 5e-6 } else { -5e-6 }).collect();
    assert!(is_silent(&sub_lsb, DEFAULT_SILENCE_RMS));

    // A short quiet word (25 ms burst at ~-60 dBFS) in an 8 s window must never be gated.
    let mut quiet_word = vec![0.0f32; 16_000 * 8];
    for s in &mut quiet_word[64_000..64_400] {
      *s = 1e-3;
    }
    assert!(!is_silent(&quiet_word, DEFAULT_SILENCE_RMS));

    // Trailing partial frame with quiet speech is also checked.
    let mut tail = vec![0.0f32; SILENCE_FRAME * 3 + 17];
    tail[SILENCE_FRAME * 3 + 5] = 5e-4;
    assert!(!is_silent(&tail, DEFAULT_SILENCE_RMS));

    // Non-finite samples are never silently skipped.
    let mut with_nan = vec![0.0f32; SILENCE_FRAME];
    with_nan[10] = f32::NAN;
    assert!(!is_silent(&with_nan, DEFAULT_SILENCE_RMS));
  }

  /// Real-weight verification harness (set `WAVO_ALIGNER_GGUF` and run with `--ignored
  /// --nocapture`).
  #[test]
  #[ignore]
  fn verify_real_weights() {
    let path = std::env::var("WAVO_ALIGNER_GGUF").expect("set WAVO_ALIGNER_GGUF");
    let g = Gguf::open(std::path::Path::new(&path)).expect("open gguf");
    let cases = [
      (
        "jfk",
        "3rd/transcribe.cpp/samples/jfk.wav",
        "en",
        "And so my fellow Americans ask not what your country can do for you ask what you can do for your country",
      ),
      ("ru", "3rd/transcribe.cpp/samples/ru.wav", "ru", "Важно различать глаголы и дополнения."),
      ("silence", "3rd/transcribe.cpp/samples/silence.wav", "en", "hello world"),
    ];
    let limits = AlignLimits::default();
    let targets = [Target::Gpu(None), Target::Cpu];
    let mut prev: Vec<(&str, Vec<WordSpan>)> = Vec::new();
    for target in targets {
      let t0 = std::time::Instant::now();
      let aligner = ForcedAligner::load(&g, target).expect("load aligner");
      let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
      let dev = aligner.device().to_string();
      println!(
        "=== backend={dev} load_ms={load_ms:.1} vocab={} vm_hwm_kb={} ===",
        aligner.vocab_len(),
        vm_hwm_kb()
      );
      let mut cur = Vec::new();
      for (name, wav_path, lang, text) in cases {
        let pcm = read_wav_f32(std::path::Path::new(wav_path));
        let tc = std::time::Instant::now();
        let spans = aligner.align_window(&pcm, text, lang, &limits).expect("align_window");
        let cold_ms = tc.elapsed().as_secs_f64() * 1000.0;
        let tw = std::time::Instant::now();
        let warm_spans =
          aligner.align_window(&pcm, text, lang, &limits).expect("align_window warm");
        let warm_ms = tw.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(spans, warm_spans, "{name}: cold vs warm mismatch");
        if name == "silence" {
          assert!(spans.is_empty(), "silence.wav should be gated by default");
          let ungated = AlignLimits { silence_rms: 0.0, ..limits };
          let raw = aligner.align_window(&pcm, text, lang, &ungated).expect("ungated silence");
          println!("  [silence ungated] words={} {:?}", raw.len(), raw);
        }
        if name == "jfk" {
          let chunked = AlignLimits { max_ts_batch: 8, ..limits };
          let chunked_spans =
            aligner.align_window(&pcm, text, lang, &chunked).expect("align_window chunked");
          assert_eq!(spans, chunked_spans, "{name}: chunked classify mismatch");
        }
        println!(
          "  [{name}] dur_ms={} cold_ms={cold_ms:.1} warm_ms={warm_ms:.1} words={} vm_hwm_kb={}",
          pcm.len() * 1000 / 16_000,
          spans.len(),
          vm_hwm_kb()
        );
        for s in &spans {
          println!("    {:>5}..{:>5} ms  {}", s.start_ms, s.end_ms, s.word);
        }
        for w in spans.windows(2) {
          assert!(w[0].start_ms <= w[0].end_ms);
          assert!(w[0].end_ms <= w[1].start_ms);
        }
        cur.push((name, spans));
      }
      if !prev.is_empty() {
        for ((name, a), (_, b)) in prev.iter().zip(&cur) {
          assert_eq!(a.len(), b.len(), "{name}: GPU vs CPU word count mismatch");
          let max_diff = a
            .iter()
            .zip(b)
            .map(|(x, y)| x.start_ms.abs_diff(y.start_ms).max(x.end_ms.abs_diff(y.end_ms)))
            .max()
            .unwrap_or(0);
          println!("  [gpu-vs-cpu {name}] max_diff_ms={max_diff}");
        }
      }
      prev = cur;
    }
  }

  fn vm_hwm_kb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
      .ok()
      .and_then(|s| {
        s.lines()
          .find(|l| l.starts_with("VmHWM:"))
          .and_then(|l| l.split_whitespace().nth(1))
          .and_then(|v| v.parse().ok())
      })
      .unwrap_or(0)
  }

  fn read_wav_f32(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read wav");
    assert_eq!(&bytes[0..4], b"RIFF");
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
      let id = &bytes[pos..pos + 4];
      let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
      pos += 8;
      if id == b"data" {
        return bytes[pos..pos + sz]
          .as_chunks::<2>()
          .0
          .iter()
          .map(|&b| i16::from_le_bytes(b) as f32 / 32768.0)
          .collect();
      }
      pos += sz + (sz & 1);
    }
    panic!("no data chunk in {}", path.display());
  }
}
