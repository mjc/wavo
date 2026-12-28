// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! The Conformer blocks of `src/conformer.rs` on the CPU, with rotary attention (GigaAM), relative
//! positions (Parakeet) or normed heads (Cohere), and the 8× subsampling.

use std::sync::{Mutex, PoisonError};

use super::gemm::{Linear, NR, Norm, gemm, gemm_norm};
use super::ops::{
  attention, conv_glu, head_norm, layer_norm, pack_pos_panels, relative_attention,
  relative_attention_with_pos_panels, silu,
};
use super::par_each;
use crate::conformer::{Attention, Config, SubsamplingKind, batch_norm};
use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::gpu::{ConvNorm, Epilogue, half, pos_rows};

pub struct Conformer {
  pub cfg: Config,
  blocks: Vec<Block>,
}

/// Per-channel weights and biases.
type Channels = (Vec<f32>, Vec<f32>);

struct Block {
  norm_ff1: Channels,
  ff1: [Linear; 2],
  norm_attn: Channels,
  mhsa: Mhsa,
  out: Linear,
  norm_conv: Channels,
  pw1: Linear,
  /// Depthwise taps `[kernel][d]` and bias.
  dw: Channels,
  conv_norm: Channels,
  pw2: Linear,
  norm_ff2: Channels,
  ff2: [Linear; 2],
  norm_out: Option<Channels>,
}

/// Maximum encoder frame count `t` retained in each block's [`PosCache`] (512 frames ≈ 41 s at
/// 8× subsampling; ~102 MiB for projected rows plus ~102 MiB for one clip's packed panels across
/// 24 Parakeet layers).
const MAX_CACHED_T: usize = 512;

/// Lazily projected standard relative positions `[pos_rows(self.t)][d]`, plus pre-packed per-head
/// panels for the most recent `t <= MAX_CACHED_T`.
///
/// Row `r` corresponds to relative position `self.t + 15 − r`, so for any `t <= self.t`, rows
/// `self.t - t .. self.t - t + pos_rows(t)` are bit-identical to projecting `t`'s table fresh.
#[derive(Default)]
struct PosCache {
  t: usize,
  data: Vec<f32>,
  panels_t: usize,
  panels: Vec<f32>,
}

impl PosCache {
  /// Returns projected rows `[pos_rows(t)][d]` for `t`'s standard sinusoidal table, populating or
  /// growing the cache lazily when `self.data` is empty or `self.t < t`.
  fn ensure(&mut self, pos: &[f32], wp: &Linear, t: usize, d: usize) -> &[f32] {
    let rows = pos_rows(t);
    if self.data.is_empty() || self.t < t {
      let mut data = vec![0.0; rows * d];
      gemm(pos, wp, &mut data, rows, Epilogue::Bias);
      self.t = t;
      self.data = data;
      self.panels_t = 0;
    }
    &self.data[(self.t - t) * d..][..rows * d]
  }

  /// Returns pre-packed per-head `pos_all` panels for `t`, reusing `self.panels` when
  /// `self.panels_t == t` and repacking from `self.data` otherwise.
  fn ensure_panels(
    &mut self,
    pos: &[f32],
    wp: &Linear,
    t: usize,
    heads: usize,
    d: usize,
  ) -> &[f32] {
    let rows = pos_rows(t);
    let _ = self.ensure(pos, wp, t, d);
    if self.panels_t != t || self.panels.is_empty() {
      let p = &self.data[(self.t - t) * d..][..rows * d];
      pack_pos_panels(p, t, heads, d, &mut self.panels);
      self.panels_t = t;
    }
    &self.panels
  }
}

enum Mhsa {
  /// `linear_q` stacked over `linear_k`: both take the rotated input.
  Rotary { qk: Linear, v: Linear },
  /// `[q | k | v]`, `linear_pos`, the position biases u and v `[heads][head_dim]`, and a lazy
  /// cache of projected standard relative positions up to [`MAX_CACHED_T`].
  Relative { qkv: Linear, pos: Linear, uv: Channels, pos_cache: Mutex<PosCache> },
  /// `[q | k | v]`, and the norms of q's and k's heads.
  Normed { qkv: Linear, norms: Channels },
}

/// Activations `[t][…]` of a call.
struct Buffers {
  x: Vec<f32>,
  y: Vec<f32>,
  /// FFN hidden `[t][d_ff]`; also v (rotary).
  h: Vec<f32>,
  /// `[t][q | k]` (rotary) or `[t][q | k | v]` (relative, normed); also the pointwise1 output
  /// `[t][2·d]` and a gated FFN's `[t][up | gate]`.
  qk: Vec<f32>,
  /// Rotary: the normalized rows rotated. Relative: the projected positions `[pos_rows(t)][d]`
  /// when `t > MAX_CACHED_T`.
  yr: Vec<f32>,
}

impl Conformer {
  pub fn load(g: &Gguf, cfg: Config) -> Result<Self> {
    if !cfg.head_dim().is_multiple_of(NR) {
      bail!("the CPU runs attention heads of a multiple of {NR} dims");
    }

    let c = &cfg;
    let blocks = crate::transformer::parallel(c.layers, |i| Block::load(g, c, i))?;
    Ok(Self { cfg, blocks })
  }

  /// The blocks over `x` `[t][d]`, with `pos` per frame head_dim / 2 cosines, then as many sines
  /// (rotary, normed), or the standard sinusoidal table `[pos_rows(t)][d]`, row r position
  /// t + 15 − r (relative).
  pub fn run(&self, x: Vec<f32>, t: usize, pos: &[f32]) -> Vec<f32> {
    let c = &self.cfg;
    let (qk, yr) = match c.attention {
      Attention::Rotary => (2 * t * c.d, t),
      Attention::Relative => (3 * t * c.d, if t > MAX_CACHED_T { pos_rows(t) } else { 0 }),
      Attention::Normed => (3 * t * c.d, 0),
    };
    let ffn = if c.gated { 2 * t * c.d_ff } else { 0 };
    let mut b = Buffers {
      y: vec![0.0; t * c.d],
      h: vec![0.0; t * c.d_ff.max(c.d)],
      qk: vec![0.0; qk.max(ffn)],
      yr: vec![0.0; yr * c.d],
      x,
    };
    for block in &self.blocks {
      block.run(c, &mut b, t, pos);
      // A block with a norm after it leaves its output in y.
      if block.norm_out.is_some() {
        std::mem::swap(&mut b.x, &mut b.y);
      }
    }

    b.x
  }
}

/// A `Channels`' weights and biases as slices.
fn n(c: &Channels) -> (&[f32], &[f32]) {
  (&c.0, &c.1)
}

fn norm_cfg<'a>(c: &Config, w: &'a Channels) -> Norm<'a> {
  match c.rms {
    Some(eps) => Norm::Rms { w: &w.0, eps },
    None => Norm::Layer { w: &w.0, b: &w.1, eps: 1e-5 },
  }
}

impl Block {
  fn load(g: &Gguf, c: &Config, i: usize) -> Result<Self> {
    let (d, f) = (c.d, c.d_ff);
    let p = |name: &str| format!("enc.blocks.{i}.{name}");
    let f32s = |name: &str, dims: &[usize]| g.tensor(&p(name), dims)?.to_f32();
    let linear = |names: &[&str], dims: &[usize]| {
      let w = names.iter().map(|n| g.tensor(&p(&format!("{n}.weight")), dims));
      let mut b = Vec::new();
      for n in names.iter().filter(|_| c.bias) {
        b.extend(f32s(&format!("{n}.bias"), &dims[dims.len() - 1..])?);
      }

      Linear::for_gemm(&w.collect::<Result<Vec<_>>>()?, b)
    };
    // An RMS norm's bias is unused: zeros.
    let norm = |n: &str| {
      let b = if c.rms.is_some() { vec![0.0; d] } else { f32s(&format!("{n}.bias"), &[d])? };
      Ok::<_, crate::Error>((f32s(&format!("{n}.weight"), &[d])?, b))
    };
    // Cohere's pointwise convs are stored as linear layers.
    let pw = |n: &str, out: usize| match c.rms {
      Some(_) => linear(&[n], &[d, out]),
      None => linear(&[n], &[1, d, out]),
    };
    let ffn = |n: &str| {
      if c.gated {
        Ok::<_, crate::Error>([
          linear(&[&format!("{n}.up_proj"), &format!("{n}.gate_proj")], &[d, f])?,
          linear(&[&format!("{n}.down_proj")], &[f, d])?,
        ])
      } else {
        Ok([
          linear(&[&format!("{n}.linear1")], &[d, f])?,
          linear(&[&format!("{n}.linear2")], &[f, d])?,
        ])
      }
    };
    let conv_norm = match c.conv_norm {
      ConvNorm::LayerNorm => norm("conv.ln")?,
      ConvNorm::Affine => batch_norm(g, &p("conv.bn"), d)?,
    };
    let dw_b = if c.bias { f32s("conv.depthwise.bias", &[d])? } else { vec![0.0; d] };
    // `[d][kernel]` in the file, `[kernel][d]` here so a tap runs over the channels.
    let w = f32s("conv.depthwise.weight", &[c.kernel, 1, d])?;
    let taps = (0..c.kernel).flat_map(|k| w.iter().skip(k).step_by(c.kernel).copied()).collect();
    let mhsa = match c.attention {
      Attention::Rotary => Mhsa::Rotary {
        qk: linear(&["attn.linear_q", "attn.linear_k"], &[d, d])?,
        v: linear(&["attn.linear_v"], &[d, d])?,
      },
      Attention::Relative => {
        let uv = |n: &str| f32s(&format!("attn.pos_bias_{n}"), &[c.head_dim(), c.heads]);
        Mhsa::Relative {
          qkv: linear(&["attn.linear_q", "attn.linear_k", "attn.linear_v"], &[d, d])?,
          pos: Linear::for_gemm(&[g.tensor(&p("attn.linear_pos.weight"), &[d, d])?], Vec::new())?,
          uv: (uv("u")?, uv("v")?),
          pos_cache: Mutex::new(PosCache::default()),
        }
      }
      Attention::Normed => {
        let names = ["attn.linear_q", "attn.linear_k", "attn.linear_v"];
        let w = names.map(|n| g.tensor(&p(&format!("{n}.weight")), &[d, d]));
        let norm = |n: &str| f32s(&format!("attn.{n}_norm.weight"), &[c.head_dim()]);
        Mhsa::Normed {
          qkv: Linear::for_gemm(&w.into_iter().collect::<Result<Vec<_>>>()?, Vec::new())?,
          norms: (norm("q")?, norm("k")?),
        }
      }
    };
    Ok(Self {
      norm_ff1: norm("norm_ff1")?,
      ff1: ffn("ff1")?,
      norm_attn: norm("norm_attn")?,
      mhsa,
      out: linear(&["attn.linear_out"], &[d, d])?,
      norm_conv: norm("norm_conv")?,
      pw1: pw("conv.pointwise1", 2 * d)?,
      dw: (taps, dw_b),
      conv_norm,
      pw2: pw("conv.pointwise2", d)?,
      norm_ff2: norm("norm_ff2")?,
      ff2: ffn("ff2")?,
      norm_out: if c.rms.is_some() { None } else { Some(norm("norm_out")?) },
    })
  }

  /// The block from `b.x` into `b.y`, or in place with no norm after it; `b.x` is scratch.
  fn run(&self, c: &Config, b: &mut Buffers, t: usize, pos: &[f32]) {
    let (d, f) = (c.d, c.d_ff);
    let Buffers { x, y, h, qk, yr } = b;
    let (y, h) = (&mut y[..t * d], &mut h[..t * f]);
    let ffn =
      |x: &mut [f32], nw: &Channels, h: &mut [f32], qk: &mut [f32], [up, down]: &[Linear; 2]| {
        if c.gated {
          let gu = &mut qk[..t * 2 * f];
          gemm_norm(x, norm_cfg(c, nw), up, gu, t, Epilogue::Bias);
          for (h, gu) in h.chunks_exact_mut(f).zip(gu.chunks_exact(2 * f)) {
            let (u, g) = gu.split_at(f);
            h.iter_mut().zip(u).zip(g).for_each(|((h, u), g)| *h = silu(*g) * u);
          }
        } else {
          gemm_norm(x, norm_cfg(c, nw), up, h, t, Epilogue::Silu);
        }
        gemm(h, down, x, t, Epilogue::Residual(0.5));
      };

    ffn(x, &self.norm_ff1, h, qk, &self.ff1);

    match &self.mhsa {
      Mhsa::Rotary { qk: w, v: wv } => {
        let (qk, yr) = (&mut qk[..t * 2 * d], &mut yr[..t * d]);
        layer_norm(x, n(&self.norm_attn), y, Some((pos, yr, c.head_dim())));
        gemm(yr, w, qk, t, Epilogue::Bias);
        let v = &mut h[..t * d];
        gemm(y, wv, v, t, Epilogue::Bias);
        attention(qk, 2 * d, v, d, y, t, c.heads);
      }
      Mhsa::Relative { qkv, pos: wp, uv, pos_cache } => {
        let qkv_out = &mut qk[..t * 3 * d];
        let rows = pos_rows(t);
        let ln_attn = Norm::Layer { w: &self.norm_attn.0, b: &self.norm_attn.1, eps: 1e-5 };
        gemm_norm(x, ln_attn, qkv, qkv_out, t, Epilogue::Bias);
        if t > MAX_CACHED_T {
          let p = &mut yr[..rows * d];
          gemm(pos, wp, p, rows, Epilogue::Bias);
          relative_attention(qkv_out, p, n(uv), y, t, c.heads);
        } else {
          let mut cache = pos_cache.lock().unwrap_or_else(PoisonError::into_inner);
          let p = cache.ensure_panels(pos, wp, t, c.heads, d);
          relative_attention_with_pos_panels(qkv_out, p, n(uv), y, t, c.heads);
        }
      }
      Mhsa::Normed { qkv, norms } => {
        let qkv_out = &mut qk[..t * 3 * d];
        gemm_norm(x, norm_cfg(c, &self.norm_attn), qkv, qkv_out, t, Epilogue::Bias);
        let eps = c.rms.unwrap_or(0.0);
        head_norm(qkv_out, [3 * d, 0, c.heads], &norms.0, eps, Some(pos));
        head_norm(qkv_out, [3 * d, d, c.heads], &norms.1, eps, Some(pos));
        attention(qkv_out, 3 * d, &qkv_out[2 * d..], 3 * d, y, t, c.heads);
      }
    }

    gemm(y, &self.out, x, t, Epilogue::Residual(1.0));

    let pw1 = &mut qk[..t * 2 * d];
    gemm_norm(x, norm_cfg(c, &self.norm_conv), &self.pw1, pw1, t, Epilogue::Bias);
    conv_glu(pw1, n(&self.dw), n(&self.conv_norm), c.conv_norm == ConvNorm::LayerNorm, y);
    gemm(y, &self.pw2, x, t, Epilogue::Residual(1.0));

    ffn(x, &self.norm_ff2, h, qk, &self.ff2);

    // The block output is norm_out(x), not the residual stream.
    if let Some(out) = &self.norm_out {
      layer_norm(x, n(out), y, None);
    }
  }
}

/// The subsampling runs in chunks of this many encoder frames, so conv2's and conv3's outputs (4×
/// the blocks' activations) never exist whole.
const CHUNK: usize = 64;

/// A 3×3 conv's taps `[9][ch]` (time tap, then frequency tap) and biases.
type Taps = (Vec<f32>, Vec<f32>);

/// The 8× subsampling of `src/conformer.rs` on the CPU (Parakeet, Cohere).
pub struct Subsampling {
  ch: usize,
  mels: usize,
  conv0: Taps,
  conv2: Taps,
  conv3: Linear,
  conv5: Taps,
  conv6: Linear,
  out: Linear,
  kind: SubsamplingKind,
}

impl Subsampling {
  pub fn load(g: &Gguf, [ch, mels, d]: [usize; 3], kind: SubsamplingKind) -> Result<Self> {
    let f32s = |name: String, dims: &[usize]| g.tensor(&name, dims)?.to_f32();
    // Weights from [ch][time tap][frequency tap] to [tap][ch].
    let conv = |i: usize| {
      let p = format!("enc.pre_encode.conv.{i}");
      let w = f32s(format!("{p}.weight"), &[3, 3, 1, ch])?;
      let w = (0..9 * ch).map(|e| w[e % ch * 9 + e / ch]).collect();
      Ok::<_, crate::Error>((w, f32s(format!("{p}.bias"), &[ch])?))
    };
    let linear = |name: &str, dims: &[usize]| {
      let bias = f32s(format!("{name}.bias"), &dims[dims.len() - 1..])?;
      Linear::for_gemm(&[g.tensor(&format!("{name}.weight"), dims)?], bias)
    };
    Ok(Self {
      ch,
      mels,
      conv0: conv(0)?,
      conv2: conv(2)?,
      conv3: linear("enc.pre_encode.conv.3", &[1, 1, ch, ch])?,
      conv5: conv(5)?,
      conv6: linear("enc.pre_encode.conv.6", &[1, 1, ch, ch])?,
      out: linear("enc.pre_encode.out", &[ch * half(half(half(mels))), d])?,
      kind,
    })
  }

  /// The subsampling of `mel` `[mel frames][mels]` into `t` frames `[t][d]`. With `valid` less
  /// than the mel frames, the frames past it are padding, masked as the GPU masks them.
  pub fn run(&self, mel: &[f32], valid: usize, t: usize) -> Vec<f32> {
    let (ch, mels) = (self.ch, self.mels);
    let cohere = self.kind == SubsamplingKind::Cohere;
    let t2 = half(half(if cohere { valid } else { mel.len() / mels }));
    let (f2, f) = (half(half(mels)), half(half(half(mels))));
    let act = if cohere { Epilogue::Silu } else { Epilogue::Relu };
    // A chunk of conv2's output rows from 2·t0 − 1 on, then conv3's.
    let mut a = vec![0.0; (2 * CHUNK + 1) * f2 * ch];
    let mut b = vec![0.0; a.len()];
    let mut h = vec![0.0; t * f * ch];
    for t0 in (0..t).step_by(CHUNK) {
      let n = CHUNK.min(t - t0);
      let rows = 2 * n + 1;
      let (a, b) = (&mut a[..rows * f2 * ch], &mut b[..rows * f2 * ch]);
      self.first(mel, valid, a, t0);
      gemm(a, &self.conv3, b, rows * f2, act);
      depthwise(b, &self.conv5, [t2, f2, ch], &mut h[t0 * f * ch..][..n * f * ch], t0);
    }

    let mut y = vec![0.0; h.len()];
    gemm(&h, &self.conv6, &mut y, t * f, act);
    // [t][f][ch] to [t][ch · f].
    for (h, y) in h.chunks_exact_mut(f * ch).zip(y.chunks_exact(f * ch)) {
      for (e, h) in h.iter_mut().enumerate() {
        *h = y[e % f * ch + e / f];
      }
    }

    let mut x = vec![0.0; t * self.out.n];
    gemm(&h, &self.out, &mut x, t, Epilogue::Bias);
    x
  }

  /// conv0 + ReLU (or SiLU) over the valid mel frames, then conv2, into `y`: its output rows from
  /// 2·`t0` − 1 on `[rows][mels / 4][ch]`, those from ⌈valid / 4⌉ on zero, as if masked. conv0's
  /// rows are computed per output row and never stored whole.
  fn first(&self, mel: &[f32], valid: usize, y: &mut [f32], t0: usize) {
    let (ch, mels) = (self.ch, self.mels);
    let (t1, f1) = (half(valid), half(mels));
    let f2 = half(f1);
    let ((w0, b0), (w2, b2)) = (&self.conv0, &self.conv2);
    par_each(
      y.chunks_exact_mut(f2 * ch).enumerate(),
      || vec![0.0; 3 * f1 * ch],
      |c0, (k, y)| {
        // Output row 2·t0 + k − 1 reads conv0's rows 4·t0 + 2·k − 3.., zero outside 0..t1.
        for (i, row) in c0.chunks_exact_mut(f1 * ch).enumerate() {
          let r = (4 * t0 + 2 * k + i).wrapping_sub(3);
          if r >= t1 {
            row.fill(0.0);
            continue;
          }

          for (c, px) in row.chunks_exact_mut(ch).enumerate() {
            px.copy_from_slice(b0);
            for (tap, w) in w0.chunks_exact(ch).enumerate() {
              let (tm, fm) = ((2 * r + tap / 3).wrapping_sub(1), (2 * c + tap % 3).wrapping_sub(1));
              let x = if tm < valid && fm < mels { mel[tm * mels + fm] } else { 0.0 };
              px.iter_mut().zip(w).for_each(|(p, w)| *p += w * x);
            }

            match self.kind {
              SubsamplingKind::Cohere => px.iter_mut().for_each(|p| *p = silu(*p)),
              SubsamplingKind::Parakeet => px.iter_mut().for_each(|p| *p = p.max(0.0)),
            }
          }
        }

        let masked = 2 * t0 + k > half(t1);
        for (fo, y) in y.chunks_exact_mut(ch).enumerate() {
          if masked {
            y.fill(0.0);
            continue;
          }

          y.copy_from_slice(b2);
          for (tap, w) in w2.chunks_exact(ch).enumerate() {
            let Some(c) = (2 * fo + tap % 3).checked_sub(1).filter(|&c| c < f1) else { continue };
            let x = &c0[(tap / 3 * f1 + c) * ch..][..ch];
            y.iter_mut().zip(w).zip(x).for_each(|((y, w), x)| *y += w * x);
          }
        }
      },
    );
  }
}

/// Depthwise 3×3 conv, stride 2, padding 1, + bias over the image `[t][f][ch]` into the output
/// rows t0.. that `y` `[rows][⌈f/2⌉][ch]` holds; `x` holds the image's rows from 2·t0 − 1 on.
fn depthwise(x: &[f32], (w, b): &Taps, image: [usize; 3], y: &mut [f32], t0: usize) {
  let [t, f, ch] = image;
  par_each(
    y.chunks_exact_mut(half(f) * ch).enumerate(),
    || (),
    |_, (k, y)| {
      for (fo, y) in y.chunks_exact_mut(ch).enumerate() {
        y.copy_from_slice(b);
        for (tap, w) in w.chunks_exact(ch).enumerate() {
          // Input row 2·(t0 + k) − 1 + tap / 3 is row 2·k + tap / 3 of `x`.
          let (ti, fi) = (2 * (t0 + k) + tap / 3, 2 * fo + tap % 3);
          if ti < 1 || ti > t || fi < 1 || fi > f {
            continue;
          }

          let x = &x[((2 * k + tap / 3) * f + fi - 1) * ch..][..ch];
          y.iter_mut().zip(w).zip(x).for_each(|((y, w), x)| *y += w * x);
        }
      }
    },
  );
}

#[cfg(test)]
mod tests {
  use half::f16;

  use super::*;
  use crate::conformer::rel_positions;
  use crate::gguf::Type;

  fn q8_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() / 32 * 34);
    for blk in vals.as_chunks::<32>().0 {
      let max = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
      let scale = if max > 0.0 { max / 127.0 } else { 0.0 };
      let d = f16::from_f32(scale);
      let inv = if d.to_f32() > 0.0 { 1.0 / d.to_f32() } else { 0.0 };
      out.extend_from_slice(&d.to_le_bytes());
      out.extend(blk.iter().map(|v| (v * inv).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    out
  }

  fn synth_weights(n: usize, k: usize, seed: usize) -> Vec<f32> {
    (0..n * k)
      .map(|i| (((i.wrapping_mul(2654435761) ^ seed) % 251) as f32 - 125.0) / 128.0)
      .collect()
  }

  fn assert_bits_eq(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
      assert_eq!(
        g.to_bits(),
        w.to_bits(),
        "{label}[{i}]: got {g} ({:#010x}) vs want {w} ({:#010x})",
        g.to_bits(),
        w.to_bits()
      );
    }
  }

  #[test]
  fn pos_cache_matches_uncached_gemm_bit_exact() {
    let d = 64;
    let vals = synth_weights(d, d, 0x1234);
    let q8 = q8_bytes(&vals);
    let f32s: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16s: Vec<u8> = vals.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();

    for (ty, bytes) in [(Type::Q8_0, q8), (Type::F16, f16s), (Type::F32, f32s)] {
      let g = Gguf::with_tensors(&[("w", &[d, d], ty, &bytes)]);
      let wp = Linear::new(&[g.tensor("w", &[d, d]).unwrap()], Vec::new()).unwrap();
      let mut cache = PosCache::default();
      assert_eq!(cache.t, 0);
      assert!(cache.data.is_empty());

      // First call populates at t = 40.
      let pos40 = rel_positions(d, 40 + 15, pos_rows(40));
      let mut want40 = vec![0.0; pos_rows(40) * d];
      gemm(&pos40, &wp, &mut want40, pos_rows(40), Epilogue::Bias);
      let got40 = cache.ensure(&pos40, &wp, 40, d).to_vec();
      assert_bits_eq(&got40, &want40, &format!("{ty:?} first t=40"));
      assert_eq!(cache.t, 40);
      let ptr40 = cache.data.as_ptr();

      // Smaller t = 17 reuses cached buffer via (cached_t - t) offset.
      let pos17 = rel_positions(d, 17 + 15, pos_rows(17));
      let mut want17 = vec![0.0; pos_rows(17) * d];
      gemm(&pos17, &wp, &mut want17, pos_rows(17), Epilogue::Bias);
      let got17 = cache.ensure(&pos17, &wp, 17, d).to_vec();
      assert_bits_eq(&got17, &want17, &format!("{ty:?} shrink t=17"));
      assert_eq!(cache.t, 40);
      assert_eq!(cache.data.as_ptr(), ptr40);

      // Larger t = 80 grows the cache.
      let pos80 = rel_positions(d, 80 + 15, pos_rows(80));
      let mut want80 = vec![0.0; pos_rows(80) * d];
      gemm(&pos80, &wp, &mut want80, pos_rows(80), Epilogue::Bias);
      let got80 = cache.ensure(&pos80, &wp, 80, d).to_vec();
      assert_bits_eq(&got80, &want80, &format!("{ty:?} grow t=80"));
      assert_eq!(cache.t, 80);
      let ptr80 = cache.data.as_ptr();

      // Equal t = 80 is a cache hit without reallocation.
      let got80_hit = cache.ensure(&pos80, &wp, 80, d).to_vec();
      assert_bits_eq(&got80_hit, &want80, &format!("{ty:?} hit t=80"));
      assert_eq!(cache.t, 80);
      assert_eq!(cache.data.as_ptr(), ptr80);
    }
  }

  fn synth_relative_conformer(cfg: Config) -> Conformer {
    let (d, f, hd, heads, k) = (cfg.d, cfg.d_ff, cfg.head_dim(), cfg.heads, cfg.kernel);
    let f32_bytes = |v: Vec<f32>| v.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<u8>>();
    let q8_mat = |rows: usize, cols: usize, seed: usize| q8_bytes(&synth_weights(rows, cols, seed));
    let ones = || f32_bytes(vec![1.0; d]);
    let zeros = || f32_bytes(vec![0.0; d]);
    let tensors: Vec<(String, Vec<usize>, Type, Vec<u8>)> = vec![
      ("enc.blocks.0.norm_ff1.weight".into(), vec![d], Type::F32, ones()),
      ("enc.blocks.0.norm_ff1.bias".into(), vec![d], Type::F32, zeros()),
      ("enc.blocks.0.ff1.linear1.weight".into(), vec![d, f], Type::Q8_0, q8_mat(f, d, 1)),
      ("enc.blocks.0.ff1.linear2.weight".into(), vec![f, d], Type::Q8_0, q8_mat(d, f, 2)),
      ("enc.blocks.0.norm_attn.weight".into(), vec![d], Type::F32, ones()),
      ("enc.blocks.0.norm_attn.bias".into(), vec![d], Type::F32, zeros()),
      ("enc.blocks.0.attn.linear_q.weight".into(), vec![d, d], Type::Q8_0, q8_mat(d, d, 3)),
      ("enc.blocks.0.attn.linear_k.weight".into(), vec![d, d], Type::Q8_0, q8_mat(d, d, 4)),
      ("enc.blocks.0.attn.linear_v.weight".into(), vec![d, d], Type::Q8_0, q8_mat(d, d, 5)),
      ("enc.blocks.0.attn.linear_pos.weight".into(), vec![d, d], Type::Q8_0, q8_mat(d, d, 6)),
      ("enc.blocks.0.attn.linear_out.weight".into(), vec![d, d], Type::Q8_0, q8_mat(d, d, 7)),
      (
        "enc.blocks.0.attn.pos_bias_u".into(),
        vec![hd, heads],
        Type::F32,
        f32_bytes(synth_weights(heads, hd, 8)),
      ),
      (
        "enc.blocks.0.attn.pos_bias_v".into(),
        vec![hd, heads],
        Type::F32,
        f32_bytes(synth_weights(heads, hd, 9)),
      ),
      ("enc.blocks.0.norm_conv.weight".into(), vec![d], Type::F32, ones()),
      ("enc.blocks.0.norm_conv.bias".into(), vec![d], Type::F32, zeros()),
      (
        "enc.blocks.0.conv.pointwise1.weight".into(),
        vec![1, d, 2 * d],
        Type::F32,
        f32_bytes(synth_weights(2 * d, d, 10)),
      ),
      (
        "enc.blocks.0.conv.depthwise.weight".into(),
        vec![k, 1, d],
        Type::F32,
        f32_bytes(synth_weights(d, k, 11)),
      ),
      ("enc.blocks.0.conv.ln.weight".into(), vec![d], Type::F32, ones()),
      ("enc.blocks.0.conv.ln.bias".into(), vec![d], Type::F32, zeros()),
      (
        "enc.blocks.0.conv.pointwise2.weight".into(),
        vec![1, d, d],
        Type::F32,
        f32_bytes(synth_weights(d, d, 12)),
      ),
      ("enc.blocks.0.norm_ff2.weight".into(), vec![d], Type::F32, ones()),
      ("enc.blocks.0.norm_ff2.bias".into(), vec![d], Type::F32, zeros()),
      ("enc.blocks.0.ff2.linear1.weight".into(), vec![d, f], Type::Q8_0, q8_mat(f, d, 13)),
      ("enc.blocks.0.ff2.linear2.weight".into(), vec![f, d], Type::Q8_0, q8_mat(d, f, 14)),
      ("enc.blocks.0.norm_out.weight".into(), vec![d], Type::F32, ones()),
      ("enc.blocks.0.norm_out.bias".into(), vec![d], Type::F32, zeros()),
    ];
    let refs: Vec<(&str, &[usize], Type, &[u8])> = tensors
      .iter()
      .map(|(n, dims, ty, b)| (n.as_str(), dims.as_slice(), *ty, b.as_slice()))
      .collect();
    let g = Gguf::with_tensors(&refs);
    Conformer::load(&g, cfg).unwrap()
  }

  fn cache_state(c: &Conformer) -> (usize, usize, *const f32, usize, usize, *const f32) {
    match &c.blocks[0].mhsa {
      Mhsa::Relative { pos_cache, .. } => {
        let guard = pos_cache.lock().unwrap();
        (
          guard.t,
          guard.data.len(),
          guard.data.as_ptr(),
          guard.panels_t,
          guard.panels.len(),
          guard.panels.as_ptr(),
        )
      }
      _ => panic!("expected Mhsa::Relative"),
    }
  }

  #[test]
  fn relative_block_cache_and_fallback_are_bit_exact() {
    let cfg = Config {
      layers: 1,
      d: 64,
      heads: 4,
      d_ff: 64,
      kernel: 3,
      conv_norm: ConvNorm::LayerNorm,
      attention: Attention::Relative,
      bias: false,
      rms: None,
      gated: false,
    };
    let conformer = synth_relative_conformer(cfg);
    // Zero load-time computation/allocation.
    let s0 = cache_state(&conformer);
    assert_eq!((s0.0, s0.1, s0.3, s0.4), (0, 0, 0, 0));

    let d = cfg.d;
    let hd = cfg.head_dim();
    let expected_panels_len = |t: usize| cfg.heads * pos_rows(t).div_ceil(NR) * NR * hd;
    let check_against_fresh = |t: usize, seed: usize, label: &str| {
      let x = synth_weights(t, d, seed);
      let pos = rel_positions(d, t as i64 + 15, pos_rows(t));
      let got = conformer.run(x.clone(), t, &pos);
      let fresh = synth_relative_conformer(cfg);
      let want = fresh.run(x, t, &pos);
      assert_bits_eq(&got, &want, label);
    };

    // 1. First call t = 40.
    check_against_fresh(40, 100, "first t=40");
    let (t0, len0, ptr0, pt0, plen0, pptr0) = cache_state(&conformer);
    assert_eq!((t0, len0, pt0, plen0), (40, pos_rows(40) * d, 40, expected_panels_len(40)));

    // 2. Repeated t = 40 (both data and panel cache hit).
    check_against_fresh(40, 105, "repeat t=40");
    assert_eq!(cache_state(&conformer), (40, len0, ptr0, 40, plen0, pptr0));

    // 3. Smaller t = 17 (offset slice for data, single-clip panels overwritten for 17).
    check_against_fresh(17, 101, "smaller t=17");
    let (t1, len1, ptr1, pt1, plen1, pptr1) = cache_state(&conformer);
    assert_eq!((t1, len1, ptr1), (40, len0, ptr0));
    assert_eq!((pt1, plen1, pptr1), (17, expected_panels_len(17), pptr0));

    // 4. Repeated t = 17 (panel cache hit).
    check_against_fresh(17, 106, "repeat t=17");
    assert_eq!(cache_state(&conformer), (40, len0, ptr0, 17, plen1, pptr1));

    // 5. Larger t = 80 (cache growth for both data and panels).
    check_against_fresh(80, 102, "larger t=80");
    let (t2, len2, ptr2, pt2, plen2, pptr2) = cache_state(&conformer);
    assert_eq!((t2, len2, pt2, plen2), (80, pos_rows(80) * d, 80, expected_panels_len(80)));

    // 6. Fallback t > MAX_CACHED_T does not grow or alter the cache.
    check_against_fresh(MAX_CACHED_T + 5, 103, "fallback t>MAX_CACHED_T");
    assert_eq!(cache_state(&conformer), (80, len2, ptr2, 80, plen2, pptr2));

    // 7. Equal t = 80 (cache hit).
    check_against_fresh(80, 104, "hit t=80");
    assert_eq!(cache_state(&conformer), (80, len2, ptr2, 80, plen2, pptr2));
  }

  #[test]
  fn relative_attention_with_pos_panels_matches_raw_bit_exact() {
    for &(heads, hd) in &[(2usize, 48usize), (4, 64)] {
      let d = heads * hd;
      let uv_u = synth_weights(heads, hd, 0x201);
      let uv_v = synth_weights(heads, hd, 0x202);
      for &t in &[1usize, 15, 16, 17, 40] {
        let qkv = synth_weights(t, 3 * d, 0x300 + t);
        let pos = synth_weights(pos_rows(t), d, 0x400 + t);
        let mut panels = Vec::new();
        pack_pos_panels(&pos, t, heads, d, &mut panels);
        let mut want = vec![0.0; t * d];
        let mut got = vec![0.0; t * d];
        relative_attention(&qkv, &pos, (&uv_u, &uv_v), &mut want, t, heads);
        relative_attention_with_pos_panels(&qkv, &panels, (&uv_u, &uv_v), &mut got, t, heads);
        assert_bits_eq(&got, &want, &format!("heads={heads} hd={hd} t={t}"));
      }
    }
  }
}
