// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Complex STFT and inverse STFT for DBS-TIGER-DnR (44.1 kHz mono, `n_fft=2048`,
//! `hop_length=512`, periodic Hann window, center reflect padding, unnormalized forward with
//! `1/N` inverse scaling).
//!
//! `crate::fft::Rfft8` only outputs 8-frame power spectra and drops phase, so this module carries
//! a small power-of-two complex FFT computed in `f64` for COLA round-trip accuracy below `1e-6`.

use std::f64::consts::TAU;

use crate::cpu::par_each;

/// STFT geometry parameters.
#[derive(Debug, Clone, Copy)]
pub struct StftConfig {
  pub n_fft: usize,
  pub hop_length: usize,
  pub win_length: usize,
}

impl StftConfig {
  /// Number of one-sided frequency bins (`n_fft / 2 + 1`).
  #[inline]
  pub const fn freq_bins(&self) -> usize {
    self.n_fft / 2 + 1
  }
}

/// Time-major one-sided complex spectrogram of shape `[n_frames, n_bins]`.
#[derive(Debug, Clone)]
pub struct Spectrogram {
  pub n_frames: usize,
  pub n_bins: usize,
  pub re: Vec<f32>,
  pub im: Vec<f32>,
}

impl Spectrogram {
  /// Allocates a zero-initialized spectrogram.
  pub fn zeros(n_frames: usize, n_bins: usize) -> Self {
    let len = n_frames * n_bins;
    Self { n_frames, n_bins, re: vec![0.0; len], im: vec![0.0; len] }
  }
}

/// Precomputed radix-2 Cooley-Tukey complex FFT plan and periodic Hann window.
pub struct StftPlan {
  cfg: StftConfig,
  window: Vec<f64>,
  bitrev: Vec<usize>,
  /// Forward twiddles `(cos(-2πk/m), sin(-2πk/m))` grouped by stage size `m = 2, 4, ..., n_fft`.
  tw_cos: Vec<f64>,
  tw_sin: Vec<f64>,
}

#[inline]
fn reflect_index(idx: isize, n: usize) -> usize {
  if n == 1 {
    return 0;
  }
  let period = (2 * (n - 1)) as isize;
  let m = idx.rem_euclid(period);
  if m < n as isize { m as usize } else { (period - m) as usize }
}

impl StftPlan {
  /// Builds an STFT/iSTFT plan for a power-of-two `n_fft`.
  pub fn new(cfg: StftConfig) -> Self {
    let n = cfg.n_fft;
    assert!(n >= 2 && n.is_power_of_two(), "n_fft must be a power of two >= 2, got {n}");
    assert!(cfg.hop_length > 0 && cfg.hop_length <= n, "invalid hop_length {}", cfg.hop_length);
    assert!(cfg.win_length > 0 && cfg.win_length <= n, "invalid win_length {}", cfg.win_length);

    let mut window = vec![0.0f64; n];
    let pad_left = (n - cfg.win_length) / 2;
    for i in 0..cfg.win_length {
      // Periodic Hann: 0.5 - 0.5 * cos(2 * pi * i / win_length).
      window[pad_left + i] = 0.5 - 0.5 * (TAU * i as f64 / cfg.win_length as f64).cos();
    }

    let log_n = n.trailing_zeros() as usize;
    let bitrev: Vec<usize> =
      (0..n).map(|i| i.reverse_bits() >> (usize::BITS as usize - log_n)).collect();

    let mut tw_cos = Vec::with_capacity(n - 1);
    let mut tw_sin = Vec::with_capacity(n - 1);
    let mut half = 1usize;
    while half < n {
      let step = -TAU / (2 * half) as f64;
      for k in 0..half {
        let angle = step * k as f64;
        tw_cos.push(angle.cos());
        tw_sin.push(angle.sin());
      }
      half *= 2;
    }

    Self { cfg, window, bitrev, tw_cos, tw_sin }
  }

  /// In-place radix-2 complex FFT (`inverse = false` for forward, `true` for inverse with `1/N`).
  fn fft_inplace(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = self.cfg.n_fft;
    for (i, &j) in self.bitrev.iter().enumerate().take(n) {
      if i < j {
        re.swap(i, j);
        im.swap(i, j);
      }
    }

    let sign = if inverse { -1.0 } else { 1.0 };
    let mut half = 1usize;
    let mut tw_off = 0usize;
    while half < n {
      let step = half * 2;
      let c_slice = &self.tw_cos[tw_off..tw_off + half];
      let s_slice = &self.tw_sin[tw_off..tw_off + half];
      let mut base = 0usize;
      while base < n {
        for k in 0..half {
          let i = base + k;
          let j = i + half;
          let wr = c_slice[k];
          let wi = sign * s_slice[k];
          let tr = wr * re[j] - wi * im[j];
          let ti = wr * im[j] + wi * re[j];
          let ur = re[i];
          let ui = im[i];
          re[i] = ur + tr;
          im[i] = ui + ti;
          re[j] = ur - tr;
          im[j] = ui - ti;
        }
        base += step;
      }
      tw_off += half;
      half = step;
    }

    if inverse {
      let inv_n = 1.0 / n as f64;
      for (r, i) in re.iter_mut().zip(im.iter_mut()) {
        *r *= inv_n;
        *i *= inv_n;
      }
    }
  }

  /// Forward STFT of mono PCM samples into a `[n_frames, n_fft / 2 + 1]` complex spectrogram,
  /// parallelized across frames with no full padded copy.
  pub fn stft(&self, signal: &[f32]) -> Spectrogram {
    let n = self.cfg.n_fft;
    let hop = self.cfg.hop_length;
    let pad = n / 2;
    let n_bins = self.cfg.freq_bins();
    if signal.is_empty() {
      return Spectrogram::zeros(0, n_bins);
    }
    let sig_len = signal.len();
    let padded_len = sig_len + 2 * pad;
    let n_frames = (padded_len - n) / hop + 1;
    let mut spec = Spectrogram::zeros(n_frames, n_bins);

    par_each(
      spec.re.chunks_exact_mut(n_bins).zip(spec.im.chunks_exact_mut(n_bins)).enumerate(),
      || (vec![0.0f64; n], vec![0.0f64; n]),
      |(re, im), (t, (dst_re, dst_im))| {
        let start = t * hop;
        if start >= pad && start + n <= pad + sig_len {
          let src = &signal[start - pad..][..n];
          for i in 0..n {
            re[i] = src[i] as f64 * self.window[i];
            im[i] = 0.0;
          }
        } else {
          let start_i = start as isize - pad as isize;
          for i in 0..n {
            re[i] = signal[reflect_index(start_i + i as isize, sig_len)] as f64 * self.window[i];
            im[i] = 0.0;
          }
        }
        self.fft_inplace(re, im, false);
        for k in 0..n_bins {
          dst_re[k] = re[k] as f32;
          dst_im[k] = im[k] as f32;
        }
      },
    );
    spec
  }

  /// Inverse STFT of a `[n_frames, n_fft / 2 + 1]` complex spectrogram trimmed to `length` samples.
  pub fn istft(&self, spec: &Spectrogram, length: usize) -> Vec<f32> {
    if length == 0 || spec.n_frames == 0 {
      return vec![0.0; length];
    }
    let n = self.cfg.n_fft;
    let hop = self.cfg.hop_length;
    let pad = n / 2;
    let n_bins = self.cfg.freq_bins();
    assert_eq!(spec.n_bins, n_bins, "expected {n_bins} frequency bins, got {}", spec.n_bins);

    let full_len = (spec.n_frames - 1) * hop + n;
    let mut out = vec![0.0f64; full_len];
    let mut win_sq = vec![0.0f64; full_len];
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];

    for t in 0..spec.n_frames {
      let row_off = t * n_bins;
      re[0] = spec.re[row_off] as f64;
      im[0] = 0.0;
      re[n_bins - 1] = spec.re[row_off + n_bins - 1] as f64;
      im[n_bins - 1] = 0.0;
      for k in 1..(n_bins - 1) {
        let rv = spec.re[row_off + k] as f64;
        let iv = spec.im[row_off + k] as f64;
        re[k] = rv;
        im[k] = iv;
        re[n - k] = rv;
        im[n - k] = -iv;
      }
      self.fft_inplace(&mut re, &mut im, true);

      let start = t * hop;
      for i in 0..n {
        let w = self.window[i];
        out[start + i] += re[i] * w;
        win_sq[start + i] += w * w;
      }
    }

    let mut result = vec![0.0f32; length];
    for (i, dst) in result.iter_mut().enumerate() {
      let pos = pad + i;
      if pos < full_len && win_sq[pos] > 1e-11 {
        *dst = (out[pos] / win_sq[pos]) as f32;
      }
    }
    result
  }

  /// Inverse STFT of multiple stem spectrograms in parallel.
  pub fn istft_many<const N: usize>(
    &self,
    specs: &[Spectrogram; N],
    length: usize,
  ) -> [Vec<f32>; N] {
    let mut outs: [Vec<f32>; N] = std::array::from_fn(|_| Vec::new());
    par_each(
      outs.iter_mut().enumerate(),
      || (),
      |_, (s, dst)| {
        *dst = self.istft(&specs[s], length);
      },
    );
    outs
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn cola_roundtrip_short_and_unaligned() {
    let cfg = StftConfig { n_fft: 2048, hop_length: 512, win_length: 2048 };
    let plan = StftPlan::new(cfg);

    for &len in &[1usize, 600, 1024, 30_000] {
      let signal: Vec<f32> = (0..len)
        .map(|i| {
          let t = i as f32 / 44_100.0;
          0.4 * (std::f32::consts::TAU * 440.0 * t).sin()
            + 0.25 * (std::f32::consts::TAU * 1760.0 * t + 0.7).cos()
            + 0.1 * ((i as f32 * 0.37).sin())
        })
        .collect();
      let spec = plan.stft(&signal);
      let recon = plan.istft(&spec, len);
      assert_eq!(recon.len(), len);
      let max_err = signal.iter().zip(&recon).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
      assert!(max_err < 1e-6, "STFT/iSTFT round-trip error {max_err} >= 1e-6 for len={len}");
    }
  }

  #[test]
  fn empty_and_silence_roundtrip() {
    let plan = StftPlan::new(StftConfig { n_fft: 2048, hop_length: 512, win_length: 2048 });
    assert!(plan.istft(&plan.stft(&[]), 0).is_empty());
    let zeros = vec![0.0f32; 4096];
    let out = plan.istft(&plan.stft(&zeros), zeros.len());
    assert_eq!(out.len(), zeros.len());
    assert!(out.iter().all(|&v| v == 0.0));
  }
}
