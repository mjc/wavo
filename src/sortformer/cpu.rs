// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The network on the CPU, as `encoder.rs` runs it on the GPU: `embed`, the mel frames stacked by
//! 8 and projected; `predict`, the transformer and the head.

use super::encoder::STACK;
use crate::cpu::gemm::{Linear, gemm};
use crate::cpu::ops::{im2col, layer_norm};
use crate::cpu::transformer::{Block, Encoder as Blocks, Norm, linear, norm, parallel};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::Epilogue;
use crate::parakeet::frontend::MELS;
use crate::transformer::Config;

pub struct Encoder {
  stack: Linear,
  embed_norm: Norm,
  blocks: Blocks,
  /// The rotary table of `ops::rope` from position 0.
  rope: Vec<f32>,
  proj: Linear,
  conv: Linear,
  hidden: Linear,
  head: Linear,
}

/// Reusable buffers across chunks on the CPU path.
#[derive(Default)]
pub struct Scratch {
  padded: Vec<f32>,
  y: Vec<f32>,
  h: Vec<f32>,
  up: Vec<f32>,
  hidden: Vec<f32>,
}

impl Encoder {
  /// Loads the network of `cfg` and the head's `width`, with the rotary table `rope`.
  pub fn new(g: &Gguf, cfg: Config, width: usize, speakers: usize, rope: Vec<f32>) -> Result<Self> {
    let (d, f) = (cfg.d, cfg.d_ff);
    let blocks = parallel(cfg.layers, |i| {
      let p = |n: &str| format!("encoder.layers.{i}.{n}");
      Ok(Block {
        norm_attn: norm(g, &p("norm1"), d, true)?,
        qkv: linear(g, &p("attn.w_qkv"), &[d, 3 * d], false)?,
        out: linear(g, &p("attn.out_proj"), &[d, d], true)?,
        norm_ffn: norm(g, &p("norm2"), d, true)?,
        fc1: linear(g, &p("ffn.net.0"), &[d, f], true)?,
        fc2: linear(g, &p("ffn.net.3"), &[f, d], true)?,
      })
    })?;
    let m = |n: &str| format!("sortformer_modules.{n}");
    Ok(Self {
      stack: linear(g, "encoder.pre_encode.proj", &[STACK * MELS, d], false)?,
      embed_norm: norm(g, "encoder.embed_norm", d, true)?,
      blocks: Blocks { norm: norm(g, "encoder.final_norm", d, true)?, cfg, blocks },
      rope,
      proj: linear(g, &m("encoder_proj"), &[d, width], true)?,
      conv: linear(g, &m("subpixel_upsample"), &[3, width, STACK * width], true)?,
      hidden: linear(g, &m("first_hidden_to_hidden"), &[width, width], true)?,
      head: linear(g, &m("single_hidden_to_spks"), &[width, speakers], true)?,
    })
  }

  /// The embeddings `[⌈m / 8⌉][d]` of `m` mel frames `[m][MELS]`, the last 8 padded with zeros,
  /// writing into `out` and reusing `scratch.padded` when tail padding is needed.
  pub fn embed_into(&self, mel: &[f32], scratch: &mut Scratch, out: &mut Vec<f32>) {
    let t = (mel.len() / MELS).div_ceil(STACK);
    let full = t * STACK * MELS;
    let input = if mel.len() == full {
      mel
    } else {
      scratch.padded.clear();
      scratch.padded.reserve(full);
      scratch.padded.extend_from_slice(mel);
      scratch.padded.resize(full, 0.0);
      scratch.padded.as_slice()
    };
    let len = t * self.stack.n;
    out.resize(len, 0.0);
    gemm(input, &self.stack, &mut out[..len], t, Epilogue::Bias);
  }

  /// Per output frame, 8 per embedding of `x` `[t][d]`, each speaker's probability:
  /// `[8t][speakers]`, written into `out` reusing `scratch`.
  pub fn predict_into(&self, x: &[f32], scratch: &mut Scratch, out: &mut Vec<f32>) {
    let (d, width) = (self.blocks.cfg.d, self.proj.n);
    let t = x.len() / d;
    scratch.y.resize(x.len(), 0.0);
    layer_norm(x, (&self.embed_norm.0, &self.embed_norm.1), &mut scratch.y[..x.len()], None);
    let y = self.blocks.run(std::mem::take(&mut scratch.y), t, Some(&self.rope));
    let h_len = t * width;
    scratch.h.resize(h_len, 0.0);
    gemm(&y, &self.proj, &mut scratch.h[..h_len], t, Epilogue::Bias);
    scratch.y = y;
    // Each frame's 8·width outputs are 8 frames of width.
    let up_len = t * STACK * width;
    scratch.up.resize(up_len, 0.0);
    gemm(
      &im2col(&scratch.h[..h_len], t, width, [3, 1, 1]),
      &self.conv,
      &mut scratch.up[..up_len],
      t,
      Epilogue::Relu,
    );
    scratch.hidden.resize(up_len, 0.0);
    gemm(
      &scratch.up[..up_len],
      &self.hidden,
      &mut scratch.hidden[..up_len],
      STACK * t,
      Epilogue::Relu,
    );
    let out_len = STACK * t * self.head.n;
    out.resize(out_len, 0.0);
    gemm(&scratch.hidden[..up_len], &self.head, &mut out[..out_len], STACK * t, Epilogue::Bias);
    super::sigmoid_inplace(&mut out[..out_len]);
  }
}
