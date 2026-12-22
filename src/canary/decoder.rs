// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Canary's 8-layer pre-LN Transformer decoder on the GPU, one token per pass: the token
//! embedding plus its sinusoidal position, a LayerNorm, then per layer causal self-attention over
//! a K/V cache, cross-attention over the encoder output (its K/V cached once) and a ReLU FFN, a
//! final LayerNorm and the output head. It follows the shape of [`crate::transformer`]'s decoder
//! with Canary's tensor names and no rotary, grouped-query or gated variants.

use super::{Config, argmax};
use crate::conformer;
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Channels, Epilogue, Gpu, Groups, Linear, Pass, attend_len};
use crate::transformer::norm;

pub struct Decoder {
  cfg: Config,
  layers: Vec<Layer>,
  embed_norm: Channels,
  norm: Channels,
  embed: Linear,
  positions: Buffer,
  head: Linear,
}

/// `qkv` is `[q | k | v]`.
struct Layer {
  norm1: Channels,
  self_qkv: Linear,
  self_out: Linear,
  norm2: Channels,
  cross_q: Linear,
  cross_kv: Linear,
  cross_out: Linear,
  norm3: Channels,
  up: Linear,
  down: Linear,
}

/// One token's activations and the caches, F16 in `Pass::pack`'s layout.
struct Steps {
  x: Buffer,
  y: Buffer,
  qkv: Buffer,
  h: Buffer,
  att: Buffer,
  /// `Pass::attend`'s scratch.
  part: Buffer,
  logits: Buffer,
  /// The cross-attention K/V of the encoder output before packing.
  scratch: Buffer,
  /// Per layer `[context][2·d]` words.
  own: Vec<Buffer>,
  /// Per layer `[frames][2·d]` words.
  cross: Vec<Buffer>,
}

/// A decoding's buffers and the bind groups recorded over them: one list per kind of pass.
pub struct State {
  steps: Steps,
  /// The token, as u32 bits.
  ids: Buffer,
  read: Buffer,
  cross_groups: Groups,
  groups: Groups,
}

/// `{prefix}.{name}` for `names` stacked along the output, each `d` to its width, with its bias.
fn stacked(gpu: &Gpu, g: &Gguf, prefix: &str, names: &[(&str, usize)], d: usize) -> Result<Linear> {
  let tensor = |n: &str, p: &str, dims: &[usize]| g.tensor(&format!("{prefix}.{n}.{p}"), dims);
  let w = names.iter().map(|&(n, w)| tensor(n, "weight", &[d, w])).collect::<Result<Vec<_>>>()?;
  let b = names
    .iter()
    .map(|&(n, w)| tensor(n, "bias", &[w]).and_then(|t| t.to_f32()))
    .collect::<Result<Vec<_>>>()?
    .concat();
  gpu.linear(&w, &b)
}

impl Decoder {
  pub fn new(gpu: &Gpu, g: &Gguf, cfg: &Config) -> Result<Self> {
    let (d, vocab, context) = (cfg.d, cfg.vocab, cfg.context);
    let layers = crate::transformer::parallel(cfg.dec_layers, |i| {
      let p = |n: &str| format!("dec.layer.{i}.{n}");
      let linear = |n: &str, dims: &[usize]| conformer::linear(gpu, g, &[p(n)], dims, true);
      Ok(Layer {
        norm1: norm(gpu, g, &p("norm1"), d, true)?,
        self_qkv: stacked(gpu, g, &p("self_attn"), &[("q", d), ("k", d), ("v", d)], d)?,
        self_out: linear("self_attn.o", &[d, d])?,
        norm2: norm(gpu, g, &p("norm2"), d, true)?,
        cross_q: linear("cross_attn.q", &[d, d])?,
        cross_kv: stacked(gpu, g, &p("cross_attn"), &[("k", d), ("v", d)], d)?,
        cross_out: linear("cross_attn.o", &[d, d])?,
        norm3: norm(gpu, g, &p("norm3"), d, true)?,
        up: linear("ffn.up", &[d, cfg.dec_ff])?,
        down: linear("ffn.down", &[cfg.dec_ff, d])?,
      })
    })?;
    Ok(Self {
      layers,
      embed_norm: norm(gpu, g, "dec.embed.norm", d, true)?,
      norm: norm(gpu, g, "dec.norm", d, true)?,
      embed: gpu.linear(&[g.tensor("dec.embed.token.weight", &[d, vocab])?], &[])?,
      positions: gpu.upload(&g.tensor("dec.embed.pos_enc", &[d, context])?.to_f32()?)?,
      head: conformer::linear(gpu, g, &["dec.head".into()], &[d, vocab], true)?,
      cfg: *cfg,
    })
  }

  /// Greedily decodes from `prompt` over the encoder output `enc` (`frames` rows), until `eos`
  /// or the decoder's context is full; returns the generated tokens without the EOS.
  pub fn generate(
    &self,
    gpu: &Gpu,
    enc: &Buffer,
    frames: usize,
    prompt: &[usize],
    eos: usize,
  ) -> Result<Vec<usize>> {
    let mut state = self.state(gpu, frames);
    {
      // The cross-attention K/V of every layer, once per encoder output.
      let State { steps, cross_groups, read, .. } = &mut state;
      gpu
        .run(cross_groups, &steps.logits, read, 1, |p| self.record_cross(p, steps, enc, frames))?;
    }

    let mut pos = 0;
    let mut logits = Vec::new();
    for &token in prompt {
      logits = self.step(gpu, &mut state, token, pos, frames)?;
      pos += 1;
    }

    let mut out = Vec::new();
    while pos < self.cfg.context {
      let next = argmax(&logits);
      if next == eos {
        break;
      }
      out.push(next);
      logits = self.step(gpu, &mut state, next, pos, frames)?;
      pos += 1;
    }
    Ok(out)
  }

  fn state(&self, gpu: &Gpu, frames: usize) -> State {
    let c = &self.cfg;
    let (d, heads, hd) = (c.d, c.dec_heads, c.d / c.dec_heads);
    let cache = |words: usize| (0..c.dec_layers).map(|_| gpu.buffer(words)).collect();
    State {
      steps: Steps {
        x: gpu.buffer(d),
        y: gpu.buffer(d),
        qkv: gpu.buffer(3 * d),
        h: gpu.buffer(c.dec_ff),
        att: gpu.buffer(d),
        part: gpu.buffer(attend_len(frames.max(c.context), heads, hd)),
        logits: gpu.buffer(c.vocab),
        scratch: gpu.buffer(frames * 2 * d),
        own: cache(c.context * 2 * d),
        cross: cache(frames * 2 * d),
      },
      ids: gpu.buffer(1),
      read: gpu.readback(c.vocab),
      cross_groups: Vec::new(),
      groups: Vec::new(),
    }
  }

  /// Records the cross-attention K and V of every layer from the encoder output `enc`.
  fn record_cross(&self, p: &mut Pass, b: &Steps, enc: &Buffer, t: usize) {
    let d = self.cfg.d;
    for (l, cache) in self.layers.iter().zip(&b.cross) {
      p.gemm(enc, &l.cross_kv, &b.scratch, t, Epilogue::Bias);
      p.pack(&b.scratch, [0, 2 * d], cache, t, d, [t, 0]);
    }
  }

  /// Records the decoder on one token at position `pos`, attending to `frames` encoder frames,
  /// and runs it; returns the logits.
  fn step(
    &self,
    gpu: &Gpu,
    state: &mut State,
    token: usize,
    pos: usize,
    frames: usize,
  ) -> Result<Vec<f32>> {
    let State { steps, groups, ids, read, .. } = state;
    gpu.write(ids, &[f32::from_bits(token as u32)]);
    gpu.run(groups, &steps.logits, read, self.cfg.vocab, |p| {
      self.record_step(p, steps, (ids, 0), pos, frames)
    })
  }

  fn record_step(
    &self,
    p: &mut Pass,
    b: &Steps,
    token: (&Buffer, usize),
    pos: usize,
    frames: usize,
  ) {
    let c = &self.cfg;
    let (d, heads, hd, _f) = (c.d, c.dec_heads, c.d / c.dec_heads, c.dec_ff);
    p.embed(&self.embed, &self.positions, &b.x, token, pos * d);
    // The embedded row is normed into y; from here y is the residual stream and x its scratch.
    p.layer_norm_row(&b.x, &self.embed_norm, &b.y, d);
    for (l, (own, cross)) in self.layers.iter().zip(b.own.iter().zip(&b.cross)) {
      p.layer_norm_row(&b.y, &l.norm1, &b.x, d);
      p.gemv(&b.x, &l.self_qkv, &b.qkv, Epilogue::Bias, 0);
      p.pack(&b.qkv, [d, 0], own, 1, d, [c.context, pos]);
      p.attend(&b.qkv, own, &b.part, &b.att, pos + 1, c.context, heads, hd, 1);
      p.gemv(&b.att, &l.self_out, &b.y, Epilogue::Residual(1.0), 0);

      p.layer_norm_row(&b.y, &l.norm2, &b.x, d);
      p.gemv(&b.x, &l.cross_q, &b.qkv, Epilogue::Bias, 0);
      p.attend(&b.qkv, cross, &b.part, &b.att, frames, frames, heads, hd, 1);
      p.gemv(&b.att, &l.cross_out, &b.y, Epilogue::Residual(1.0), 0);

      p.layer_norm_row(&b.y, &l.norm3, &b.x, d);
      p.gemv(&b.x, &l.up, &b.h, Epilogue::Relu, 0);
      p.gemv(&b.h, &l.down, &b.y, Epilogue::Residual(1.0), 0);
    }

    p.layer_norm_row(&b.y, &self.norm, &b.x, d);
    p.gemv(&b.x, &self.head, &b.logits, Epilogue::Bias, 0);
  }
}
