// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Log-mel features as transcribe.cpp computes them for Parakeet (`src/transcribe-mel.cpp`):
//! pre-emphasis in f64 before 256 zeros of padding on each side, symmetric Hann(400) centred in an
//! f64 FFT of 512, power cast to f32, Slaney filterbank, `ln(mel + floor)`, then each mel bin
//! normalized over all frames but the last, which is zero. Ultra’s initial and repeat decodes
//! adjust the default floor (2⁻²⁴) to the input level. The diarizer takes the log-mel without
//! the normalization. The GGUF's dither is never applied. Frames are computed in blocks on threads.

use std::f64::consts::PI;
use std::ops::Range;

use crate::cpu::ops;
use crate::error::Result;
use crate::fft::Rfft8;
use crate::gguf::Gguf;

pub const MELS: usize = 128;
pub const N_FFT: usize = 512;
pub const WINDOW: usize = 400;
pub const HOP: usize = 160;
pub const PRE_EMPHASIS: f32 = 0.97;
pub const F_MAX: f32 = 8000.0;
const BINS: usize = N_FFT / 2 + 1;
const ULTRA_POWER: f64 = 0.0039810717; // -24 dBFS RMS
const LOG_EPS: f32 = 1.0 / (1 << 24) as f32;

// Scale the additive log floor with the power of active 100 ms blocks.
// With a uniform gain g this adds 2 ln(g) to every bin before mean subtraction.
fn relative_floor(pcm: &[f32], target_power: f64) -> f32 {
  let energy = |block: &[f32]| block.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
  let total = energy(pcm);
  if total == 0.0 {
    return LOG_EPS;
  }
  // Ignore blocks more than 20 dB below the clip's RMS, including silence.
  let threshold = total / (100.0 * pcm.len() as f64);
  let mut active = 0.0;
  let mut samples = 0;
  for block in pcm.chunks(10 * HOP) {
    let power = energy(block);
    if power >= threshold * block.len() as f64 {
      active += power;
      samples += block.len();
    }
  }
  let power = active / samples as f64;
  // Below -60 dBFS, 16-bit PCM has only about 32 counts RMS. Keep the
  // original floor there and fade in the adjustment over the next 12 dB.
  if power <= 1e-6 {
    return LOG_EPS;
  }
  let scale = power / target_power;
  let weight = ((power / 1e-6).log10() / 1.2).min(1.);
  LOG_EPS * scale.powf(weight) as f32
}

/// Checks that the GGUF's `stt.frontend.*` keys describe this frontend.
pub fn check(g: &Gguf) -> Result<()> {
  for (key, want) in [("type", "mel"), ("window", "hann"), ("normalize", "per_feature")] {
    g.check(&format!("stt.frontend.{key}"), &[want])?;
  }
  for (key, want) in [
    ("sample_rate", 16000),
    ("num_mels", MELS),
    ("n_fft", N_FFT),
    ("win_length", WINDOW),
    ("hop_length", HOP),
  ] {
    g.check(&format!("stt.frontend.{key}"), &[want as u32])?;
  }
  for (key, want) in [("pre_emphasis", PRE_EMPHASIS), ("f_min", 0.0), ("f_max", F_MAX)] {
    g.check(&format!("stt.frontend.{key}"), &[want])?;
  }
  Ok(())
}
/// Frames per L1-resident pre-emphasis tile (~44 KiB in `f64`, plus ~40 KiB FFT scratch).
const TILE_FRAMES: usize = 32;
/// Minimum frames before splitting across 4 threads beats thread-spawn overhead.
const PAR_MIN_FRAMES: usize = 256;

pub struct Frontend {
  window: Vec<f64>,
  filters: ops::MelFilterbank<f32>,
  fft: Rfft8<f64>,
}

impl Frontend {
  pub fn new() -> Self {
    let pad = (N_FFT - WINDOW) / 2;
    let window = (0..N_FFT)
      .map(|i| match i.wrapping_sub(pad) {
        k if k < WINDOW => 0.5 - 0.5 * (2.0 * PI * k as f64 / (WINDOW - 1) as f64).cos(),
        _ => 0.0,
      })
      .collect();
    let filters = ops::MelFilterbank::new(&slaney_filterbank(), BINS);
    Self { window, filters, fft: Rfft8::new(N_FFT) }
  }

  /// Features of 16 kHz PCM, time-major `[pcm.len() / 160 + 1][MELS]`; empty below 3 frames, too
  /// few for the normalization.
  pub fn compute(&self, pcm: &[f32]) -> Vec<f32> {
    self.compute_with_floor(pcm, LOG_EPS)
  }

  pub(super) fn compute_ultra(&self, pcm: &[f32]) -> Vec<f32> {
    self.compute_with_floor(pcm, relative_floor(pcm, ULTRA_POWER))
  }

  pub(super) fn compute_repeat(&self, pcm: &[f32]) -> Vec<f32> {
    // A quieter effective level can change the token that led into a run of blanks.
    self.compute_with_floor(pcm, relative_floor(pcm, 0.0001)) // -40 dBFS RMS
  }

  fn compute_with_floor(&self, pcm: &[f32], floor: f32) -> Vec<f32> {
    let frames = pcm.len() / HOP + 1;
    if frames < 3 {
      return Vec::new();
    }

    // Compute frames 0..n (leaving the final trailing frame zero) and normalize in place.
    let n = frames - 1;
    let mut mel = vec![0f32; frames * MELS];
    let body = &mut mel[..n * MELS];
    self.par_log_mel(pcm, 0, body, floor);
    let mut mean = [0.0f64; MELS];
    for row in body.as_chunks::<MELS>().0 {
      for (m, &x) in mean.iter_mut().zip(row) {
        *m += x as f64;
      }
    }
    let inv_n = 1.0 / n as f64;
    for m in &mut mean {
      *m *= inv_n;
    }
    let mut var = [0.0f64; MELS];
    for row in body.as_chunks::<MELS>().0 {
      for ((v, &m), &x) in var.iter_mut().zip(&mean).zip(row) {
        let d = x as f64 - m;
        *v += d * d;
      }
    }
    let inv_nm1 = 1.0 / (n - 1) as f64;
    let eps = 1e-5f32 as f64;
    for v in &mut var {
      *v = 1.0 / ((*v * inv_nm1).sqrt() + eps);
    }
    for row in body.as_chunks_mut::<MELS>().0 {
      for ((x, &m), &iv) in row.iter_mut().zip(&mean).zip(&var) {
        *x = ((*x as f64 - m) * iv) as f32;
      }
    }
    mel
  }

  /// The log-mel of `frames`, time-major `[frames.len()][MELS]`: frames of the whole `pcm`, up to
  /// `pcm.len() / 160 + 1` of them, computed from only the samples they cover.
  pub fn log_mel(&self, pcm: &[f32], frames: Range<usize>) -> Vec<f32> {
    let n_frames = frames.len();
    if n_frames == 0 {
      return Vec::new();
    }
    let mut mel = vec![0f32; n_frames * MELS];
    self.par_log_mel(pcm, frames.start, &mut mel, LOG_EPS);
    mel
  }

  fn par_log_mel(&self, pcm: &[f32], start: usize, out: &mut [f32], floor: f32) {
    ops::par_frame_chunks(out, MELS, start, PAR_MIN_FRAMES, |f0, slice| {
      self.log_mel_range(pcm, f0, slice, floor);
    });
  }

  fn log_mel_range(&self, pcm: &[f32], frame0: usize, out: &mut [f32], floor: f32) {
    let total_frames = out.len() / MELS;
    let tile_cap = (TILE_FRAMES.min(total_frames) - 1) * HOP + N_FFT;
    let mut padded = vec![0.0f64; tile_cap];
    let (mut re, mut im) = ([[0f64; 8]; N_FFT / 2], [[0f64; 8]; N_FFT / 2]);
    let mut power = [[0f32; 8]; BINS];
    let half = N_FFT / 2;
    let pe = PRE_EMPHASIS as f64;

    for (tile_idx, tile_out) in out.chunks_mut(TILE_FRAMES * MELS).enumerate() {
      let tile_start = frame0 + tile_idx * TILE_FRAMES;
      let tile_frames = tile_out.len() / MELS;
      let pad = tile_start * HOP;
      let len = (tile_frames - 1) * HOP + N_FFT;
      let buf = &mut padded[..len];

      let mut fill_lo = 0usize;
      let mut fill_hi = 0usize;
      if !pcm.is_empty() {
        let i_lo = pad.saturating_sub(half).max(1);
        let i_hi = (pad + len).saturating_sub(half).min(pcm.len());
        if i_lo < i_hi {
          fill_lo = i_lo + half - pad;
          fill_hi = i_hi + half - pad;
          let dst = &mut buf[fill_lo..fill_hi];
          for ((d, &cur), &prev) in
            dst.iter_mut().zip(&pcm[i_lo..i_hi]).zip(&pcm[i_lo - 1..i_hi - 1])
          {
            *d = cur as f64 - pe * prev as f64;
          }
        }
      }
      buf[..fill_lo].fill(0.0);
      buf[fill_hi..].fill(0.0);
      if !pcm.is_empty() && pad <= half && half < pad + len {
        buf[half - pad] = pcm[0] as f64;
      }

      for (batch, chunk) in tile_out.chunks_mut(8 * MELS).enumerate() {
        let base = batch * 8;
        let count = chunk.len() / MELS;
        let last = count - 1;
        let fs = std::array::from_fn(|l| &buf[(base + l.min(last)) * HOP..][..N_FFT]);
        self.fft.power_windowed(fs, &self.window, &mut re, &mut im, &mut power);
        self.filters.apply8(&power, chunk, count);
        ops::ln_add_inplace(chunk, floor);
      }
    }
  }
}

/// librosa's `mel(sr=16000, n_fft=512, n_mels=128, fmin=0, fmax=8000, norm='slaney')` as
/// `build_mel_filterbank_slaney` in transcribe.cpp's `src/transcribe-mel.cpp` computes it.
fn slaney_filterbank() -> Vec<f32> {
  const FSP: f64 = 200.0 / 3.0;
  const MIN_LOG_HZ: f64 = 1000.0;
  let min_log_mel = MIN_LOG_HZ / FSP;
  let log_step = 6.4f64.ln() / 27.0;
  let hz_to_mel = |hz: f64| {
    if hz < MIN_LOG_HZ { hz / FSP } else { min_log_mel + (hz / MIN_LOG_HZ).ln() / log_step }
  };
  let mel_to_hz = |mel: f64| {
    if mel < min_log_mel { mel * FSP } else { MIN_LOG_HZ * (log_step * (mel - min_log_mel)).exp() }
  };
  let mel_max = hz_to_mel(F_MAX as f64);
  let hz: Vec<f64> =
    (0..MELS + 2).map(|m| mel_to_hz(mel_max * m as f64 / (MELS + 1) as f64)).collect();
  let mut out = vec![0f32; MELS * BINS];
  for (m, row) in out.as_chunks_mut::<BINS>().0.iter_mut().enumerate() {
    let enorm = 2.0 / (hz[m + 2] - hz[m]);
    for (k, w) in row.iter_mut().enumerate() {
      let f = 16000.0 * k as f64 / N_FFT as f64;
      let lower = (f - hz[m]) / (hz[m + 1] - hz[m]);
      let upper = (hz[m + 2] - f) / (hz[m + 2] - hz[m + 1]);
      *w = (lower.min(upper).max(0.0) * enorm) as f32;
    }
  }
  out
}

#[cfg(test)]
mod tests {
  #[test]
  fn ultra_floor_ignores_silence_and_tracks_power() {
    use super::{HOP, LOG_EPS};
    let relative_floor = |pcm: &[f32]| super::relative_floor(pcm, super::ULTRA_POWER);

    assert_eq!(relative_floor(&[]), LOG_EPS);
    assert_eq!(relative_floor(&[0.; HOP * 10]), LOG_EPS);
    assert_eq!(relative_floor(&[0.0005; HOP * 10]), LOG_EPS);
    let mut pcm = vec![0.125; HOP * 10];
    let floor = relative_floor(&pcm);
    pcm.resize(30 * HOP, 0.);
    assert_eq!(relative_floor(&pcm), floor);
    pcm.iter_mut().for_each(|x| *x *= 0.25);
    assert_eq!(relative_floor(&pcm), floor / 16.);
  }

  #[test]
  fn ultra_features_are_stable_under_uniform_gain() {
    let frontend = super::Frontend::new();
    let mut pcm: Vec<_> = (0..16_000).map(|i| (i as f32 * 0.1).sin() * 0.1).collect();
    pcm[..3200].fill(0.);
    let original = frontend.compute_ultra(&pcm);
    pcm.iter_mut().for_each(|x| *x *= 0.25);
    let quiet = frontend.compute_ultra(&pcm);
    assert_eq!(original.len(), quiet.len());
    for (a, b) in original.iter().zip(quiet) {
      assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }
  }

  #[test]
  fn short_input() {
    let frontend = super::Frontend::new();
    assert!(frontend.compute(&[0.1; 319]).is_empty());
    let mel = frontend.compute(&[0.1; 320]);
    assert_eq!(mel.len(), 3 * super::MELS);
    assert!(mel.iter().all(|x| x.is_finite()));
  }

  /// A range of frames is the same as those frames of the whole audio, at the edges too.
  #[test]
  fn frame_ranges() {
    let frontend = super::Frontend::new();
    let pcm: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
    let all = frontend.log_mel(&pcm, 0..101);
    for r in [0..1, 0..7, 3..40, 95..101, 100..101] {
      let m = super::MELS;
      assert_eq!(frontend.log_mel(&pcm, r.clone()), all[r.start * m..r.end * m], "{r:?}");
    }
  }
}
