// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::ARCH;
use crate::error::{Result, bail};
use crate::gguf::Gguf;

/// The widest head, set by the GPU attention kernel (`Pass::g4_attend`); Gemma 4 uses 256 and 512.
pub(super) const MAX_HEAD: usize = crate::gpu::G4_MAX_HEAD;

// ============================================================================
// Configuration
// ============================================================================

#[derive(Clone, Debug)]
pub(crate) struct Config {
  pub layers: usize,
  pub d: usize,
  /// The widest feed-forward block (buffers are sized for it).
  pub d_ff: usize,
  /// Per-layer feed-forward width: shared layers are double wide in this family.
  pub ffn: Vec<usize>,
  pub heads: usize,
  pub kv_heads: usize,
  /// Head width of sliding-window layers.
  pub hd_swa: usize,
  /// Head width of full-attention layers.
  pub hd_full: usize,
  pub rope_theta_swa: f32,
  pub rope_theta_full: f32,
  pub sliding_window: usize,
  /// Per layer: `true` for sliding-window attention, `false` for full attention.
  pub sliding: Vec<bool>,
  pub shared_kv_layers: usize,
  pub ple_dim: usize,
  pub rms_eps: f32,
  pub softcap: f32,
  pub vocab: usize,
  pub max_pos: usize,
  pub bos: u32,
  pub eos: u32,
  pub turn_start: u32,
  pub turn_end: u32,
}

impl Config {
  pub fn load(g: &Gguf) -> Result<Self> {
    g.check("general.architecture", &[ARCH])?;
    g.check("tokenizer.ggml.model", &[ARCH])?;
    let u = |k: &str| -> Result<usize> { Ok(g.get::<u32>(&format!("gemma4.{k}"))? as usize) };
    let layers = u("block_count")?;
    let d = u("embedding_length")?;
    let ffn: Vec<usize> =
      g.array::<u32>("gemma4.feed_forward_length")?.into_iter().map(|n| n as usize).collect();
    let d_ff = ffn.iter().copied().max().unwrap_or(0);
    let heads = u("attention.head_count")?;
    let kv_heads = u("attention.head_count_kv")?;
    let hd_full = u("attention.key_length")?;
    let hd_swa = u("attention.key_length_swa")?;
    let v_full = u("attention.value_length")?;
    let v_swa = u("attention.value_length_swa")?;
    if hd_full != v_full || hd_swa != v_swa {
      bail!("gemma4 key_length ({hd_full}/{hd_swa}) != value_length ({v_full}/{v_swa})");
    }
    let (rd_full, rd_swa) = (u("rope.dimension_count")?, u("rope.dimension_count_swa")?);
    if rd_full != hd_full || rd_swa != hd_swa {
      bail!("gemma4 rope dimensions ({rd_full}/{rd_swa}) != head widths ({hd_full}/{hd_swa})");
    }
    let rope_theta_full = g.get::<f32>("gemma4.rope.freq_base")?;
    let rope_theta_swa = g.get::<f32>("gemma4.rope.freq_base_swa")?;
    let rms_eps = g.get::<f32>("gemma4.attention.layer_norm_rms_epsilon")?;
    let sliding_window = u("attention.sliding_window")?;
    let shared_kv_layers =
      g.get::<u32>("gemma4.attention.shared_kv_layers").map_or(0, |n| n as usize);
    let ple_dim = u("embedding_length_per_layer_input")?;
    let max_pos = u("context_length")?;
    let softcap = g.get::<f32>("gemma4.final_logit_softcapping").unwrap_or(0.0);

    let pattern = g.optional_array::<bool>("gemma4.attention.sliding_window_pattern")?;
    let sliding = if pattern.len() >= layers {
      pattern[..layers].to_vec()
    } else if pattern.is_empty() {
      // Default 5:1 pattern: every fifth layer attends fully.
      (0..layers).map(|i| i % 5 != 4).collect()
    } else {
      bail!("gemma4.attention.sliding_window_pattern has {} entries, need {layers}", pattern.len());
    };

    let tokens = g.array::<&str>("tokenizer.ggml.tokens")?;
    let find = |piece: &str| {
      tokens
        .iter()
        .position(|t| *t == piece)
        .map(|i| i as u32)
        .ok_or_else(|| crate::Error::Model(format!("gemma4 vocabulary lacks {piece:?}")))
    };
    let bos = match g.get::<u32>("tokenizer.ggml.bos_token_id") {
      Ok(id) => id,
      Err(_) => find("<bos>")?,
    };
    let eos = match g.get::<u32>("tokenizer.ggml.eos_token_id") {
      Ok(id) => id,
      Err(_) => find("<turn|>")?,
    };
    let turn_start = find("<|turn>")?;
    let turn_end = find("<turn|>")?;

    let cfg = Self {
      layers,
      d,
      d_ff,
      ffn,
      heads,
      kv_heads,
      hd_swa,
      hd_full,
      rope_theta_swa,
      rope_theta_full,
      sliding_window,
      sliding,
      shared_kv_layers,
      ple_dim,
      rms_eps,
      softcap,
      vocab: tokens.len(),
      max_pos,
      bos,
      eos,
      turn_start,
      turn_end,
    };
    cfg.validate()?;
    Ok(cfg)
  }

  pub fn validate(&self) -> Result<()> {
    if self.layers == 0 || self.sliding.len() != self.layers {
      bail!("invalid gemma4 layer count ({})", self.layers);
    }
    if self.d == 0 || !self.d.is_multiple_of(32) || self.d_ff == 0 || !self.d_ff.is_multiple_of(32)
    {
      bail!("gemma4 hidden ({}) and ffn ({}) must be positive multiples of 32", self.d, self.d_ff);
    }
    if self.ffn.len() != self.layers || self.ffn.iter().any(|&n| n == 0 || !n.is_multiple_of(32)) {
      bail!(
        "gemma4 feed_forward_length needs {layers} positive multiples of 32",
        layers = self.layers
      );
    }
    if self.heads == 0 || self.kv_heads == 0 || !self.heads.is_multiple_of(self.kv_heads) {
      bail!("invalid gemma4 attention heads: {}Q, {}KV", self.heads, self.kv_heads);
    }
    for (name, hd) in [("key_length", self.hd_full), ("key_length_swa", self.hd_swa)] {
      if hd == 0 || !hd.is_multiple_of(2) || hd > MAX_HEAD {
        bail!("unsupported gemma4 {name}: {hd} (max {MAX_HEAD})");
      }
    }
    if self.sliding_window == 0 {
      bail!("gemma4 sliding_window must be positive");
    }
    if self.shared_kv_layers >= self.layers {
      bail!(
        "gemma4 shared_kv_layers ({}) leaves no layer with its own K/V ({})",
        self.shared_kv_layers,
        self.layers
      );
    }
    if self.shared_kv_layers > 0 && self.layers - self.shared_kv_layers < 2 {
      bail!("gemma4 needs at least two layers with their own K/V to share them");
    }
    if self.shared_kv_layers > 0 {
      let start = self.layers - self.shared_kv_layers;
      for i in start..self.layers {
        let src = start - if self.sliding[i] { 2 } else { 1 };
        if self.hd(src) != self.hd(i) {
          bail!("gemma4 shared K/V layer {i} reads layer {src} of another head width");
        }
      }
    }
    if self.ple_dim == 0 || !self.ple_dim.is_multiple_of(4) {
      bail!("unsupported gemma4 embedding_length_per_layer_input: {}", self.ple_dim);
    }
    for (name, v) in [
      ("rms_epsilon", self.rms_eps),
      ("rope_theta", self.rope_theta_full),
      ("rope_theta_swa", self.rope_theta_swa),
    ] {
      if !v.is_finite() || v <= 0.0 {
        bail!("invalid gemma4 {name}: {v}");
      }
    }
    if !self.softcap.is_finite() || self.softcap < 0.0 {
      bail!("invalid gemma4 final_logit_softcapping: {}", self.softcap);
    }
    for (name, id) in [
      ("bos", self.bos),
      ("eos", self.eos),
      ("<|turn>", self.turn_start),
      ("<turn|>", self.turn_end),
    ] {
      if id as usize >= self.vocab {
        bail!("gemma4 {name} token ({id}) out of vocab range ({})", self.vocab);
      }
    }
    Ok(())
  }

  /// The head width of layer `i`.
  pub fn hd(&self, i: usize) -> usize {
    if self.sliding[i] { self.hd_swa } else { self.hd_full }
  }

  /// Number of layers that own their own K/V cache (`0..own_kv_layers()`).
  pub fn own_kv_layers(&self) -> usize {
    self.layers - self.shared_kv_layers
  }

  /// Whether layer `i` reads its K/V from an earlier layer's cache.
  pub fn is_shared(&self, i: usize) -> bool {
    self.shared_kv_layers > 0 && i >= self.layers - self.shared_kv_layers
  }

  /// The layer whose K/V cache layer `i` reads: itself, or the last layer of its own kind before
  /// the sharing starts (`start - 2` for a sliding layer, `start - 1` for a full one).
  pub fn kv_source(&self, i: usize) -> usize {
    if !self.is_shared(i) {
      return i;
    }
    let start = self.layers - self.shared_kv_layers;
    start - if self.sliding[i] { 2 } else { 1 }
  }

  pub fn group(&self) -> usize {
    self.heads / self.kv_heads
  }

  pub fn is_stop(&self, id: u32) -> bool {
    id == self.eos || id == self.turn_end
  }

  /// A rotary table of `positions` rows, `hd` floats each: `hd/2` cosines, then as many sines.
  /// `factors` divides each pair's frequency (proportional RoPE), as the model's `rope_freqs`.
  pub fn rope_table(
    &self,
    theta: f32,
    hd: usize,
    positions: usize,
    factors: Option<&[f32]>,
  ) -> Vec<f32> {
    let half = hd / 2;
    let inv: Vec<f64> = (0..half)
      .map(|j| {
        let f = factors.and_then(|f| f.get(j)).copied().unwrap_or(1.0) as f64;
        (theta as f64).powf(-((2 * j) as f64) / hd as f64) / f
      })
      .collect();
    let mut out = Vec::with_capacity(positions * hd);
    for pos in 0..positions {
      let angles = inv.iter().map(|f| pos as f64 * f);
      let (cos, sin): (Vec<f32>, Vec<f32>) =
        angles.map(|a| (a.cos() as f32, a.sin() as f32)).unzip();
      out.extend_from_slice(&cos);
      out.extend_from_slice(&sin);
    }
    out
  }
}

// ============================================================================
