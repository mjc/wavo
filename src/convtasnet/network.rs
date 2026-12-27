// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Libri2Mix Conv-TasNet. All feature matrices are frame-major.

use crate::cpu::gemm::{Linear, gemm};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::Epilogue;

const WIDTH: usize = 512;
const BOTTLENECK: usize = 128;
const FILTER: usize = 32;
const STRIDE: usize = FILTER / 2;

struct Norm {
  gamma: Vec<f32>,
  beta: Vec<f32>,
}

fn vector(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>> {
  g.tensor(name, &[n])?.to_f32()
}

fn projection(g: &Gguf, name: &str, inputs: usize, outputs: usize) -> Result<Linear> {
  let weight = g.tensor(&format!("{name}.weight"), &[inputs, outputs])?;
  Linear::new(&[weight], vector(g, &format!("{name}.bias"), outputs)?)
}

fn prelu(x: &mut [f32], slope: f32) {
  for v in x {
    if *v < 0.0 {
      *v *= slope;
    }
  }
}

impl Norm {
  fn load(g: &Gguf, name: &str) -> Result<Self> {
    Ok(Self {
      gamma: vector(g, &format!("{name}.gamma"), WIDTH)?,
      beta: vector(g, &format!("{name}.beta"), WIDTH)?,
    })
  }

  // One mean and variance across both time and channels, then a channel-wise affine.
  fn apply(&self, x: &mut [f32]) {
    let mean = (x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64) as f32;
    let variance = x.iter().map(|&v| f64::from(v - mean).powi(2)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (variance as f32 + 1e-8).sqrt();
    for row in x.as_chunks_mut::<WIDTH>().0 {
      for ((v, scale), bias) in row.iter_mut().zip(&self.gamma).zip(&self.beta) {
        *v = (*v - mean) * inv * scale + bias;
      }
    }
  }
}

struct Block {
  expand: Linear,
  input_slope: f32,
  input_norm: Norm,
  taps: [[f32; WIDTH]; 3],
  bias: Vec<f32>,
  output_slope: f32,
  output_norm: Norm,
  residual: Linear,
  skip: Linear,
}

impl Block {
  fn load(g: &Gguf, i: usize) -> Result<Self> {
    let base = format!("masker.TCN.{i}");
    let p = format!("{base}.shared_block");
    let weights = g.tensor(&format!("{p}.3.weight"), &[3, WIDTH])?.to_f32()?;
    Ok(Self {
      expand: projection(g, &format!("{p}.0"), BOTTLENECK, WIDTH)?,
      input_slope: vector(g, &format!("{p}.1.weight"), 1)?[0],
      input_norm: Norm::load(g, &format!("{p}.2"))?,
      taps: std::array::from_fn(|k| std::array::from_fn(|c| weights[3 * c + k])),
      bias: vector(g, &format!("{p}.3.bias"), WIDTH)?,
      output_slope: vector(g, &format!("{p}.4.weight"), 1)?[0],
      output_norm: Norm::load(g, &format!("{p}.5"))?,
      residual: projection(g, &format!("{base}.res_conv"), WIDTH, BOTTLENECK)?,
      skip: projection(g, &format!("{base}.skip_conv"), WIDTH, BOTTLENECK)?,
    })
  }

  fn depthwise(&self, src: &[f32], dst: &mut [f32], dilation: usize) {
    let step = dilation * WIDTH;
    for (i, row) in dst.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
      row.copy_from_slice(&self.bias);
      let at = i * WIDTH;
      for (offset, tap) in
        [at.checked_sub(step), Some(at), Some(at + step)].into_iter().zip(&self.taps)
      {
        if let Some(x) = offset.and_then(|o| src.get(o..o + WIDTH)) {
          for ((y, v), w) in row.iter_mut().zip(x).zip(tap) {
            *y += v * w;
          }
        }
      }
    }
  }
}

pub(super) struct Network {
  encoder: Linear,
  norm: Norm,
  reduce: Linear,
  blocks: Vec<Block>,
  slope: f32,
  mask: Linear,
  decoder: Linear,
}

impl Network {
  pub(super) fn load(g: &Gguf) -> Result<Self> {
    g.check("general.architecture", &["convtasnet"])?;
    g.check("stt.convtasnet.sample_rate", &[16000u32])?;
    Ok(Self {
      encoder: Linear::new(&[g.tensor("encoder.filterbank._filters", &[FILTER, WIDTH])?], vec![])?,
      norm: Norm::load(g, "masker.bottleneck.0")?,
      reduce: projection(g, "masker.bottleneck.1", WIDTH, BOTTLENECK)?,
      blocks: (0..24).map(|i| Block::load(g, i)).collect::<Result<_>>()?,
      slope: vector(g, "masker.mask_net.0.weight", 1)?[0],
      mask: projection(g, "masker.mask_net.1", BOTTLENECK, 2 * WIDTH)?,
      decoder: Linear::new(&[g.tensor("decoder.filterbank._filters", &[WIDTH, FILTER])?], vec![])?,
    })
  }

  pub(super) fn separate(&self, pcm: &[f32]) -> [Vec<f32>; 2] {
    let frames = (pcm.len() - FILTER) / STRIDE + 1;
    let mut banks = Vec::with_capacity(frames * FILTER);
    for window in pcm.windows(FILTER).step_by(STRIDE) {
      banks.extend_from_slice(window);
    }
    let mut encoded = vec![0.; frames * WIDTH];
    gemm(&banks, &self.encoder, &mut encoded, frames, Epilogue::Bias);
    let mut x = encoded.clone();
    self.norm.apply(&mut x);
    let mut residual = vec![0.; frames * BOTTLENECK];
    gemm(&x, &self.reduce, &mut residual, frames, Epilogue::Bias);
    let mut skip = vec![0.; residual.len()];
    let mut y = vec![0.; x.len()];
    for (i, block) in self.blocks.iter().enumerate() {
      gemm(&residual, &block.expand, &mut x, frames, Epilogue::Bias);
      prelu(&mut x, block.input_slope);
      block.input_norm.apply(&mut x);
      block.depthwise(&x, &mut y, 1 << (i % 8));
      prelu(&mut y, block.output_slope);
      block.output_norm.apply(&mut y);
      gemm(&y, &block.skip, &mut skip, frames, Epilogue::Residual(1.0));
      if i + 1 < self.blocks.len() {
        gemm(&y, &block.residual, &mut residual, frames, Epilogue::Residual(1.0));
      }
    }
    prelu(&mut skip, self.slope);
    let mut masks = vec![0.; 2 * x.len()];
    gemm(&skip, &self.mask, &mut masks, frames, Epilogue::Relu);
    std::array::from_fn(|source| {
      for (t, row) in x.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
        let mask = &masks[(2 * t + source) * WIDTH..];
        for ((v, m), e) in row.iter_mut().zip(mask).zip(&encoded[t * WIDTH..]) {
          *v = m * e;
        }
      }
      gemm(&x, &self.decoder, &mut banks, frames, Epilogue::Bias);
      let mut out = vec![0.; pcm.len()];
      for (t, frame) in banks.as_chunks::<FILTER>().0.iter().enumerate() {
        for (v, sample) in out[t * STRIDE..].iter_mut().zip(frame) {
          *v += sample;
        }
      }
      out
    })
  }
}
