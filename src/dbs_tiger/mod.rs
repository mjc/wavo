// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Pure-Rust implementation of `JusperLee/DBS-TIGER-DnR` soundtrack separation
//! (`[music, sfx, speech]` at 44.1 kHz mono), with CPU and portable GPU separator backends.

mod dechunker;
mod gpu;
mod router;
mod separator;
mod stft;

#[cfg(test)]
use std::path::Path;
use std::sync::Mutex;

use dechunker::{Dechunker, FreqRefineBlock, NUM_SOURCES, RegionDechunker};
use gpu::GpuSeparator;
use router::{Conv2d, ENERGY_HIDDEN, LstmDir, RegionChunker, RegionSpec, Router};
use separator::{
  AttConvActNorm, AttentionHead2d, ConcatBlock, DwConv1d, DwConvNorm, GlobLn, GlobalAttMlp,
  InjectionMultiSum, Mhsa2d, PackedLinear, Separator, SeparatorPath, UConvBlock,
  transpose_dw_weight,
};
use stft::{StftConfig, StftPlan};

use crate::error::{Result, bail};
use crate::gguf::Gguf;
use crate::{Device, meta};

/// Verified production architecture constants for `JusperLee/DBS-TIGER-DnR`
/// (`22da7d4cd3ea63f9365181008bff1c0d2ab6fb2b`).
#[cfg(test)]
const DEFAULT_REGIONS: [(usize, usize, bool); 4] =
  [(0, 40, true), (40, 80, true), (80, 352, false), (352, 1025, false)];

/// Validated model configuration read from `stt.dbs_tiger.*` GGUF metadata.
#[derive(Debug, Clone)]
pub struct Config {
  pub sample_rate: usize,
  pub stft: StftConfig,
  pub num_sources: usize,
  pub embed_dim: usize,
  pub hidden_dim: usize,
  pub depth: usize,
  pub n_iter: usize,
  pub n_head: usize,
  pub hid_chan: usize,
  pub v_head: usize,
  pub max_chunks: usize,
  pub chunk_samples: usize,
  pub hop_samples: usize,
  pub regions: Vec<RegionSpec>,
}

enum SepBackend {
  Cpu(Box<Separator>),
  Gpu(Box<Mutex<GpuSeparator>>),
}

/// Pure-Rust runtime for DBS-TIGER-DnR, with optional GPU separator acceleration.
pub struct DbsTiger {
  pub config: Config,
  stft: StftPlan,
  router: Router,
  separator: SepBackend,
  device: Device,
  dechunker: Dechunker,
}

/// Raised-cosine overlap-add accumulator state. For `hop < chunk <= 2 * hop` (including default
/// 6 s / 3 s), `w_in[k] + (1.0 - w_in[k]) == 1.0`, so no weight array is allocated.
struct OlaPlan {
  chunk: usize,
  hop: usize,
  fade: Vec<f32>,
  w_sum: Option<Vec<f32>>,
}

impl OlaPlan {
  fn new(total: usize, chunk: usize, hop: usize) -> Self {
    let needs_wsum = chunk > 2 * hop;
    let fade_len = if hop == chunk {
      0
    } else if needs_wsum {
      chunk / 2
    } else {
      chunk - hop
    };
    let fade = if fade_len == 0 {
      Vec::new()
    } else {
      let inv = std::f64::consts::PI / fade_len as f64;
      (0..fade_len).map(|k| (0.5 * (1.0 - ((k as f64 + 0.5) * inv).cos())) as f32).collect()
    };
    Self { chunk, hop, fade, w_sum: needs_wsum.then(|| vec![0.0f32; total]) }
  }

  fn fade_bounds(&self, w_idx: usize, n_win: usize, valid: usize) -> (usize, usize) {
    let f_len = self.fade.len();
    let fade_in_end = if w_idx > 0 { f_len } else { 0 };
    let fade_out_start = if w_idx + 1 < n_win { self.chunk - f_len } else { valid };
    (fade_in_end, fade_out_start)
  }

  fn accumulate(
    &self,
    dst: &mut [f32],
    src: &[f32],
    pos: usize,
    valid: usize,
    w_idx: usize,
    n_win: usize,
  ) {
    let out = &mut dst[pos..pos + valid];
    if self.hop == self.chunk {
      for (d, &v) in out.iter_mut().zip(&src[..valid]) {
        *d += v;
      }
      return;
    }
    let (fade_in_end, fade_out_start) = self.fade_bounds(w_idx, n_win, valid);
    // For `hop < chunk <= 2 * hop`, `fade.len() = chunk - hop <= hop`, so `fade_in_end <=
    // fade_out_start` and the trailing window always has `valid > fade.len()`.
    for (d, (&v, &w)) in
      out[..fade_in_end].iter_mut().zip(src[..fade_in_end].iter().zip(&self.fade))
    {
      *d += v * w;
    }
    for (d, &v) in
      out[fade_in_end..fade_out_start].iter_mut().zip(&src[fade_in_end..fade_out_start])
    {
      *d += v;
    }
    if w_idx + 1 < n_win {
      for (k, (d, &v)) in
        out[fade_out_start..valid].iter_mut().zip(&src[fade_out_start..valid]).enumerate()
      {
        *d += v * (1.0 - self.fade[k]);
      }
    }
  }

  fn accumulate_weight(&mut self, pos: usize, valid: usize, w_idx: usize, n_win: usize) {
    let (fade_in_end, fade_out_start) = self.fade_bounds(w_idx, n_win, valid);
    let Some(ws) = self.w_sum.as_mut() else {
      return;
    };
    let out = &mut ws[pos..pos + valid];
    for (d, &w) in out[..fade_in_end].iter_mut().zip(&self.fade) {
      *d += w;
    }
    for d in &mut out[fade_in_end..fade_out_start] {
      *d += 1.0;
    }
    if w_idx + 1 < n_win {
      for (k, d) in out[fade_out_start..valid].iter_mut().enumerate() {
        *d += 1.0 - self.fade[k];
      }
    }
  }

  fn normalize<const N: usize>(self, acc: &mut [Vec<f32>; N]) {
    let Some(ws) = self.w_sum else {
      return;
    };
    for stem in acc {
      for (v, &w) in stem.iter_mut().zip(&ws) {
        if w > 0.0 {
          *v /= w;
        }
      }
    }
  }
}

/// Computes window start positions `[0, hop, 2*hop, ...]` until `pos + chunk >= total`.
fn ola_starts(total: usize, chunk: usize, hop: usize) -> Vec<usize> {
  let mut starts = Vec::new();
  let mut pos = 0usize;
  loop {
    starts.push(pos);
    if pos + chunk >= total {
      break;
    }
    pos += hop;
  }
  starts
}

impl DbsTiger {
  /// Loads and validates a `general.architecture = "dbs_tiger"` GGUF file for CPU execution.
  #[cfg(test)]
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    let g = Gguf::open(path.as_ref())?;
    Self::from_gguf(&g)
  }

  /// Loads and validates from an already-opened [`Gguf`] for CPU execution.
  pub fn from_gguf(g: &Gguf) -> Result<Self> {
    let cfg = read_config(g)?;
    let stft = StftPlan::new(cfg.stft);
    let router = load_router(g, &cfg)?;
    let separator = SepBackend::Cpu(Box::new(load_separator(g, &cfg)?));
    let dechunker = load_dechunker(g, &cfg)?;
    Ok(Self {
      config: cfg,
      stft,
      router,
      separator,
      device: crate::cpu::device().clone(),
      dechunker,
    })
  }

  /// Loads and validates a `general.architecture = "dbs_tiger"` GGUF file with the separator on
  /// a GPU adapter (`index` from `crate::devices()`).
  #[cfg(test)]
  pub fn load_gpu(path: impl AsRef<Path>, fast: bool, index: Option<usize>) -> Result<Self> {
    let g = Gguf::open(path.as_ref())?;
    Self::from_gguf_gpu(&g, fast, index)
  }

  /// Loads and validates from an already-opened [`Gguf`] with the separator on a GPU adapter.
  pub fn from_gguf_gpu(g: &Gguf, fast: bool, index: Option<usize>) -> Result<Self> {
    let cfg = read_config(g)?;
    let stft = StftPlan::new(cfg.stft);
    let router = load_router(g, &cfg)?;
    let (separator, device) = if cfg.depth >= 3 && cfg.hidden_dim.is_multiple_of(64) {
      let gpu = GpuSeparator::load(g, &cfg, fast, index)?;
      let device = gpu.device().clone();
      (SepBackend::Gpu(Box::new(Mutex::new(gpu))), device)
    } else {
      (SepBackend::Cpu(Box::new(load_separator(g, &cfg)?)), crate::cpu::device().clone())
    };
    let dechunker = load_dechunker(g, &cfg)?;
    Ok(Self { config: cfg, stft, router, separator, device, dechunker })
  }

  /// The device the separator runs on (GPU adapter or CPU fallback).
  pub fn device(&self) -> &Device {
    &self.device
  }

  fn run_separator(&self, spec: &stft::Spectrogram) -> (Vec<f32>, Vec<router::RegionPartition>) {
    let routed = self.router.forward(spec);
    let separated = match &self.separator {
      SepBackend::Gpu(gpu) => gpu
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .forward(&routed.tokens, routed.total_chunks, spec.n_frames)
        .expect("GPU separator failed"),
      SepBackend::Cpu(cpu) => cpu.forward(&routed.tokens, routed.total_chunks, spec.n_frames),
    };
    (separated, routed.partitions)
  }

  fn prepare_chunk<'a>(
    &self,
    pcm: &'a [f32],
    pos: usize,
    valid: usize,
    pad_buf: &'a mut Vec<f32>,
  ) -> &'a [f32] {
    let chunk = self.config.chunk_samples;
    if valid == chunk {
      &pcm[pos..pos + chunk]
    } else {
      // Match upstream inference.py: zero-pad partial trailing windows to `chunk` samples.
      pad_buf.clear();
      pad_buf.reserve(chunk);
      pad_buf.extend_from_slice(&pcm[pos..pos + valid]);
      pad_buf.resize(chunk, 0.0);
      pad_buf.as_slice()
    }
  }

  /// Separates a single chunk of mono PCM samples into `[music, sfx, speech]`, each matching
  /// `pcm.len()`. Uses the GPU separator when loaded via [`load_gpu`](Self::load_gpu).
  pub fn separate_chunk(&self, pcm: &[f32]) -> [Vec<f32>; NUM_SOURCES] {
    let len = pcm.len();
    if len == 0 {
      return [Vec::new(), Vec::new(), Vec::new()];
    }
    let spec = self.stft.stft(pcm);
    let (separated, partitions) = self.run_separator(&spec);
    let stem_specs = self.dechunker.forward(&separated, &partitions, &spec);
    drop(separated);
    self.stft.istft_many(&stem_specs, len)
  }

  /// Separates a single chunk of mono PCM samples and returns only the `speech` stem (`index 2`),
  /// allocating only one stem spectrogram and running one inverse STFT.
  pub fn separate_chunk_speech(&self, pcm: &[f32]) -> Vec<f32> {
    let len = pcm.len();
    if len == 0 {
      return Vec::new();
    }
    let spec = self.stft.stft(pcm);
    let (separated, partitions) = self.run_separator(&spec);
    let speech_spec = self.dechunker.forward_speech(&separated, &partitions, &spec);
    drop(separated);
    self.stft.istft(&speech_spec, len)
  }

  /// Runs chunked separation, overlapping GPU separator chunk `k` with CPU `dechunk+istft+OLA`
  /// of chunk `k-1` and `stft+router` of chunk `k+1` via `std::thread::scope`.
  #[allow(clippy::too_many_arguments)]
  fn run_chunked(
    &self,
    pcm: &[f32],
    mut finish_chunk: impl FnMut(
      usize,
      usize,
      usize,
      usize,
      usize,
      &[f32],
      &[router::RegionPartition],
      &stft::Spectrogram,
    ),
  ) {
    let total = pcm.len();
    let chunk = self.config.chunk_samples;
    let hop = self.config.hop_samples;
    let starts = ola_starts(total, chunk, hop);
    let n_win = starts.len();
    let mut pad_buf = Vec::new();
    let SepBackend::Gpu(gpu) = &self.separator else {
      for (w_idx, &pos) in starts.iter().enumerate() {
        let valid = (total - pos).min(chunk);
        let input = self.prepare_chunk(pcm, pos, valid, &mut pad_buf);
        let spec = self.stft.stft(input);
        let (separated, partitions) = self.run_separator(&spec);
        finish_chunk(w_idx, n_win, pos, valid, chunk, &separated, &partitions, &spec);
      }
      return;
    };
    if n_win <= 1 {
      let valid = (total - starts[0]).min(chunk);
      let input = self.prepare_chunk(pcm, starts[0], valid, &mut pad_buf);
      let spec = self.stft.stft(input);
      let (separated, partitions) = self.run_separator(&spec);
      finish_chunk(0, n_win, starts[0], valid, chunk, &separated, &partitions, &spec);
      return;
    }

    struct PendingChunk {
      idx: usize,
      pos: usize,
      valid: usize,
      sep: Vec<f32>,
      parts: Vec<router::RegionPartition>,
      spec: stft::Spectrogram,
    }

    let first_valid = (total - starts[0]).min(chunk);
    let first_in = self.prepare_chunk(pcm, starts[0], first_valid, &mut pad_buf);
    let mut cur_spec = self.stft.stft(first_in);
    let mut cur_routed = self.router.forward(&cur_spec);
    let mut prev: Option<PendingChunk> = None;

    for (k, &pos_k) in starts.iter().enumerate() {
      let valid_k = (total - pos_k).min(chunk);
      let next_info = (k + 1 < n_win).then(|| {
        let pos_n = starts[k + 1];
        (pos_n, (total - pos_n).min(chunk))
      });
      let (sep_k, next_prep) = std::thread::scope(|s| {
        let gpu_job = s.spawn(|| {
          gpu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .forward(&cur_routed.tokens, cur_routed.total_chunks, cur_spec.n_frames)
            .expect("GPU separator failed")
        });
        if let Some(p) = prev.take() {
          finish_chunk(p.idx, n_win, p.pos, p.valid, chunk, &p.sep, &p.parts, &p.spec);
          drop(p);
        }
        let next_prep = next_info.map(|(pos_n, valid_n)| {
          let inp = self.prepare_chunk(pcm, pos_n, valid_n, &mut pad_buf);
          let sp = self.stft.stft(inp);
          let rt = self.router.forward(&sp);
          (sp, rt)
        });
        (gpu_job.join().expect("GPU separator thread panicked"), next_prep)
      });
      prev = Some(PendingChunk {
        idx: k,
        pos: pos_k,
        valid: valid_k,
        sep: sep_k,
        parts: cur_routed.partitions,
        spec: cur_spec,
      });
      if let Some((sp, rt)) = next_prep {
        cur_spec = sp;
        cur_routed = rt;
      } else {
        cur_routed.partitions = Vec::new();
        cur_routed.tokens = Vec::new();
        cur_spec = stft::Spectrogram::zeros(0, 0);
      }
    }

    if let Some(p) = prev.take() {
      finish_chunk(p.idx, n_win, p.pos, p.valid, chunk, &p.sep, &p.parts, &p.spec);
    }
  }

  /// Separates mono PCM of arbitrary length using raised-cosine crossfaded overlap-add
  /// (`chunk_samples = 264_600` / 6.0 s, `hop_samples = 132_300` / 3.0 s by default), preserving
  /// exact sample length and mixture consistency across every seam.
  pub fn separate(&self, pcm: &[f32]) -> [Vec<f32>; NUM_SOURCES] {
    let total = pcm.len();
    let chunk = self.config.chunk_samples;
    let hop = self.config.hop_samples;
    if total == 0 {
      return [Vec::new(), Vec::new(), Vec::new()];
    }
    if total <= chunk {
      return self.separate_chunk(pcm);
    }

    let mut plan = OlaPlan::new(total, chunk, hop);
    let mut acc = [vec![0.0f32; total], vec![0.0f32; total], vec![0.0f32; total]];

    self.run_chunked(pcm, |w_idx, n_win, pos, valid, chunk, sep, parts, spec| {
      let stem_specs = self.dechunker.forward(sep, parts, spec);
      let stems = self.stft.istft_many(&stem_specs, chunk);
      for s in 0..NUM_SOURCES {
        plan.accumulate(&mut acc[s], &stems[s], pos, valid, w_idx, n_win);
      }
      plan.accumulate_weight(pos, valid, w_idx, n_win);
    });

    plan.normalize(&mut acc);
    acc
  }

  /// Separates mono PCM of arbitrary length using raised-cosine crossfaded overlap-add and returns
  /// only the `speech` stem (`separate(pcm)[2]`), allocating only one stem buffer.
  pub fn separate_speech(&self, pcm: &[f32]) -> Vec<f32> {
    let total = pcm.len();
    let chunk = self.config.chunk_samples;
    let hop = self.config.hop_samples;
    if total == 0 {
      return Vec::new();
    }
    if total <= chunk {
      return self.separate_chunk_speech(pcm);
    }

    let mut plan = OlaPlan::new(total, chunk, hop);
    let mut acc = [vec![0.0f32; total]];

    self.run_chunked(pcm, |w_idx, n_win, pos, valid, chunk, sep, parts, spec| {
      let speech_spec = self.dechunker.forward_speech(sep, parts, spec);
      let speech = self.stft.istft(&speech_spec, chunk);
      plan.accumulate(&mut acc[0], &speech, pos, valid, w_idx, n_win);
      plan.accumulate_weight(pos, valid, w_idx, n_win);
    });

    plan.normalize(&mut acc);
    acc.into_iter().next().unwrap()
  }
}

fn read_u32(g: &Gguf, key: &str) -> Result<usize> {
  Ok(g.get::<u32>(key)? as usize)
}

fn read_config(g: &Gguf) -> Result<Config> {
  g.check("general.architecture", &[meta::SEPARATION_ARCH])?;
  let p = "stt.dbs_tiger";

  let sample_rate = read_u32(g, &format!("{p}.sample_rate"))?;
  let n_fft = read_u32(g, &format!("{p}.n_fft"))?;
  let hop_length = read_u32(g, &format!("{p}.hop_length"))?;
  let win_length = read_u32(g, &format!("{p}.win_length"))?;
  let num_sources = read_u32(g, &format!("{p}.num_sources"))?;
  let embed_dim = read_u32(g, &format!("{p}.embed_dim"))?;
  let hidden_dim = read_u32(g, &format!("{p}.hidden_dim"))?;
  let depth = read_u32(g, &format!("{p}.depth"))?;
  let n_iter = read_u32(g, &format!("{p}.n_iter"))?;
  let n_head = read_u32(g, &format!("{p}.n_head"))?;
  let hid_chan = read_u32(g, &format!("{p}.hid_chan"))?;
  let v_head = read_u32(g, &format!("{p}.v_head"))?;
  let max_chunks = read_u32(g, &format!("{p}.max_chunks"))?;
  let chunk_samples = read_u32(g, &format!("{p}.chunk_samples"))?;
  let hop_samples = read_u32(g, &format!("{p}.hop_samples"))?;

  if sample_rate == 0 {
    bail!("dbs_tiger sample_rate must be > 0");
  }
  if n_fft < 8 || !n_fft.is_power_of_two() {
    bail!("dbs_tiger n_fft must be a power of two >= 8, got {n_fft}");
  }
  if hop_length == 0 || hop_length > n_fft {
    bail!("dbs_tiger hop_length {hop_length} out of range 1..={n_fft}");
  }
  if win_length != n_fft {
    bail!("dbs_tiger win_length {win_length} must equal n_fft {n_fft}");
  }
  if num_sources != NUM_SOURCES {
    bail!("dbs_tiger num_sources {num_sources}, only {NUM_SOURCES} supported");
  }
  if embed_dim == 0 || !embed_dim.is_multiple_of(2) {
    bail!("dbs_tiger embed_dim {embed_dim} must be a positive even integer");
  }
  if !(2 * embed_dim).is_multiple_of(num_sources) {
    bail!("dbs_tiger 2 * embed_dim must be divisible by num_sources ({num_sources})");
  }
  if n_head == 0 || hid_chan == 0 || v_head == 0 || n_head * v_head != embed_dim {
    bail!(
      "dbs_tiger invalid attention dims: n_head={n_head}, hid_chan={hid_chan}, v_head={v_head}, \
       embed_dim={embed_dim}"
    );
  }
  if hidden_dim == 0 || depth < 2 || n_iter == 0 || max_chunks == 0 {
    bail!(
      "dbs_tiger invalid model dims: hidden={hidden_dim}, depth={depth}, n_iter={n_iter}, \
       max_chunks={max_chunks}"
    );
  }
  if chunk_samples == 0 || hop_samples == 0 || hop_samples > chunk_samples {
    bail!("dbs_tiger invalid chunking: chunk={chunk_samples}, hop={hop_samples}");
  }

  let starts = g.array::<u32>(&format!("{p}.region_starts"))?;
  let ends = g.array::<u32>(&format!("{p}.region_ends"))?;
  let energies = g.array::<u32>(&format!("{p}.region_energy"))?;
  if starts.is_empty() || starts.len() != ends.len() || starts.len() != energies.len() {
    bail!("dbs_tiger region metadata arrays must be non-empty and equal length");
  }

  let n_bins = n_fft / 2 + 1;
  let mut expected_start = 0usize;
  let mut regions = Vec::with_capacity(starts.len());
  for i in 0..starts.len() {
    let s = starts[i] as usize;
    let e = ends[i] as usize;
    let en = energies[i];
    if s != expected_start || e <= s || e > n_bins {
      bail!("dbs_tiger region {i} [{s}, {e}) does not contiguously cover [0, {n_bins})");
    }
    if en > 1 {
      bail!("dbs_tiger region_energy[{i}] must be 0 or 1, got {en}");
    }
    regions.push(RegionSpec { f_start: s, f_end: e, use_energy: en == 1 });
    expected_start = e;
  }
  if expected_start != n_bins {
    bail!("dbs_tiger regions end at {expected_start}, expected {n_bins}");
  }

  let stems = g.array::<&str>(&format!("{p}.stems"))?;
  if stems != ["music", "sfx", "speech"] {
    bail!("dbs_tiger stems must be [music, sfx, speech], got {stems:?}");
  }

  Ok(Config {
    sample_rate,
    stft: StftConfig { n_fft, hop_length, win_length },
    num_sources,
    embed_dim,
    hidden_dim,
    depth,
    n_iter,
    n_head,
    hid_chan,
    v_head,
    max_chunks,
    chunk_samples,
    hop_samples,
    regions,
  })
}

pub(super) fn load_f32(g: &Gguf, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
  g.tensor(name, dims)?.to_f32()
}

pub(super) fn load_scalar(g: &Gguf, name: &str) -> Result<f32> {
  Ok(load_f32(g, name, &[1])?[0])
}

fn load_packed_linear(
  g: &Gguf,
  w_name: &str,
  b_name: &str,
  k: usize,
  n: usize,
) -> Result<PackedLinear> {
  let bias = load_f32(g, b_name, &[n])?;
  let w = g.tensor(w_name, &[k, n])?;
  PackedLinear::from_tensor_with_bias(w, bias)
}

fn load_packed_linear_nobias(g: &Gguf, w_name: &str, k: usize, n: usize) -> Result<PackedLinear> {
  let w = g.tensor(w_name, &[k, n])?;
  PackedLinear::from_tensor_with_bias(w, Vec::new())
}

pub(super) fn load_glob_ln(g: &Gguf, prefix: &str, c: usize) -> Result<GlobLn> {
  let weight = load_f32(g, &format!("{prefix}.weight"), &[c])?;
  let bias = load_f32(g, &format!("{prefix}.bias"), &[c])?;
  Ok(GlobLn { weight, bias })
}

pub(super) fn load_dw_conv_norm(
  g: &Gguf,
  prefix: &str,
  c: usize,
  kernel: usize,
  stride: usize,
  has_bias: bool,
) -> Result<DwConvNorm> {
  let weight_raw = load_f32(g, &format!("{prefix}.weight"), &[kernel, c])?;
  let weight = transpose_dw_weight(&weight_raw, c, kernel);
  let bias = if has_bias { load_f32(g, &format!("{prefix}.bias"), &[c])? } else { vec![0.0; c] };
  let norm = load_glob_ln(g, &format!("{prefix}.norm"), c)?;
  Ok(DwConvNorm {
    conv: DwConv1d { channels: c, kernel, stride, pad: kernel / 2, weight, bias, has_bias },
    norm,
  })
}

fn load_ims(g: &Gguf, prefix: &str, c: usize, kernel: usize) -> Result<InjectionMultiSum> {
  Ok(InjectionMultiSum {
    local: load_dw_conv_norm(g, &format!("{prefix}.local"), c, kernel, 1, false)?,
    gate: load_dw_conv_norm(g, &format!("{prefix}.gate"), c, kernel, 1, false)?,
    val: load_dw_conv_norm(g, &format!("{prefix}.val"), c, kernel, 1, false)?,
  })
}

fn load_att_block(g: &Gguf, prefix: &str, k: usize, n: usize) -> Result<AttConvActNorm> {
  Ok(AttConvActNorm {
    linear: load_packed_linear(g, &format!("{prefix}.weight"), &format!("{prefix}.bias"), k, n)?,
    norm_w: load_f32(g, &format!("{prefix}.norm.weight"), &[n])?,
    norm_b: load_f32(g, &format!("{prefix}.norm.bias"), &[n])?,
    prelu: load_scalar(g, &format!("{prefix}.prelu"))?,
  })
}

fn load_router(g: &Gguf, cfg: &Config) -> Result<Router> {
  let d = cfg.embed_dim;
  let lstm_in = d + ENERGY_HIDDEN;
  let lstm_h = d / 2;

  let c1_dims = g.dims("router.conv1.weight")?;
  if c1_dims.len() != 4 || c1_dims[0] != 3 || c1_dims[1] != 3 || c1_dims[2] != 2 {
    bail!("router.conv1.weight shape {c1_dims:?}, expected [3, 3, 2, out_ch]");
  }
  let c1_out = c1_dims[3];
  let c1_w = load_f32(g, "router.conv1.weight", &[3, 3, 2, c1_out])?;
  let c1_b = load_f32(g, "router.conv1.bias", &[c1_out])?;
  let conv1 = Conv2d {
    out_ch: c1_out,
    in_ch: 2,
    kh: 3,
    kw: 3,
    stride_f: 1,
    stride_t: 2,
    pad_f: 1,
    pad_t: 1,
    linear: PackedLinear::from_row_major(&c1_w, 3 * 3 * 2, c1_out, c1_b),
  };

  let c2_dims = g.dims("router.conv2.weight")?;
  if c2_dims.len() != 4 || c2_dims[0] != 3 || c2_dims[1] != 3 || c2_dims[2] != c1_out {
    bail!("router.conv2.weight shape {c2_dims:?}, expected [3, 3, {c1_out}, out_ch]");
  }
  let c2_out = c2_dims[3];
  let c2_w = load_f32(g, "router.conv2.weight", &[3, 3, c1_out, c2_out])?;
  let c2_b = load_f32(g, "router.conv2.bias", &[c2_out])?;
  let conv2 = Conv2d {
    out_ch: c2_out,
    in_ch: c1_out,
    kh: 3,
    kw: 3,
    stride_f: 1,
    stride_t: 2,
    pad_f: 1,
    pad_t: 1,
    linear: PackedLinear::from_row_major(&c2_w, 3 * 3 * c1_out, c2_out, c2_b),
  };

  let conv3 = load_packed_linear(g, "router.conv3.weight", "router.conv3.bias", c2_out, d)?;
  let energy_proj =
    load_packed_linear(g, "router.energy.weight", "router.energy.bias", 3, ENERGY_HIDDEN)?;

  let load_dir = |tag: &str| -> Result<LstmDir> {
    let gates = 4 * lstm_h;
    let bias = load_f32(g, &format!("router.lstm.{tag}.bias"), &[gates])?;
    let w_ih_t = g.tensor(&format!("router.lstm.{tag}.w_ih"), &[lstm_in, gates])?;
    let w_ih_raw = w_ih_t.to_f32()?;
    let mut w_c = vec![0.0f32; gates * d];
    let mut w_e = vec![0.0f32; gates * ENERGY_HIDDEN];
    for r in 0..gates {
      let row = &w_ih_raw[r * lstm_in..][..lstm_in];
      w_c[r * d..][..d].copy_from_slice(&row[..d]);
      w_e[r * ENERGY_HIDDEN..][..ENERGY_HIDDEN].copy_from_slice(&row[d..]);
    }
    let w_hh_t = g.tensor(&format!("router.lstm.{tag}.w_hh"), &[lstm_h, gates])?;
    Ok(LstmDir {
      hidden_size: lstm_h,
      w_ih_c: PackedLinear::from_row_major(&w_c, d, gates, bias),
      w_ih_e: PackedLinear::from_row_major(&w_e, ENERGY_HIDDEN, gates, Vec::new()),
      w_hh: PackedLinear::from_tensor_with_bias(w_hh_t, Vec::new())?,
    })
  };

  let attn_h = (d / 2).max(1);
  let chunkers = cfg
    .regions
    .iter()
    .enumerate()
    .map(|(r, reg)| {
      let p = format!("router.chunker.{r}");
      Ok(RegionChunker {
        alpha: load_scalar(g, &format!("{p}.alpha"))?,
        beta: load_scalar(g, &format!("{p}.beta"))?,
        gamma: load_scalar(g, &format!("{p}.gamma"))?,
        residual_scale: load_scalar(g, &format!("{p}.residual_scale"))?,
        boundary_pool_gain: load_scalar(g, &format!("{p}.boundary_pool_gain"))?,
        interior_pool_gain: load_scalar(g, &format!("{p}.interior_pool_gain"))?,
        bias: load_f32(g, &format!("{p}.bias"), &[reg.width()])?,
        gn_w: load_f32(g, &format!("{p}.gn.weight"), &[2])?,
        gn_b: load_f32(g, &format!("{p}.gn.bias"), &[2])?,
        proj: load_packed_linear(g, &format!("{p}.proj.weight"), &format!("{p}.proj.bias"), 2, d)?,
        attn0: load_packed_linear(
          g,
          &format!("{p}.attn0.weight"),
          &format!("{p}.attn0.bias"),
          d,
          attn_h,
        )?,
        attn2: load_packed_linear(
          g,
          &format!("{p}.attn2.weight"),
          &format!("{p}.attn2.bias"),
          attn_h,
          1,
        )?,
      })
    })
    .collect::<Result<Vec<_>>>()?;

  Ok(Router {
    embed_dim: d,
    max_chunks: cfg.max_chunks,
    regions: cfg.regions.clone(),
    conv1,
    conv2,
    conv3,
    energy_proj,
    lstm_fwd: load_dir("fwd")?,
    lstm_bwd: load_dir("bwd")?,
    band_emb: load_f32(g, "router.sim.band_emb", &[d, cfg.regions.len()])?,
    sim_q: load_packed_linear_nobias(g, "router.sim.w_q", d, d)?,
    sim_k: load_packed_linear_nobias(g, "router.sim.w_k", d, d)?,
    energy_strength: load_scalar(g, "router.sim.energy_strength")?,
    chunkers,
  })
}

fn load_path(g: &Gguf, cfg: &Config, name: &str) -> Result<SeparatorPath> {
  let d = cfg.embed_dim;
  let h = cfg.hidden_dim;
  let p = format!("sep.{name}");
  let up = format!("{p}.uconv");

  let spp = (0..cfg.depth)
    .map(|l| load_dw_conv_norm(g, &format!("{up}.spp.{l}"), h, 5, if l == 0 { 1 } else { 2 }, true))
    .collect::<Result<Vec<_>>>()?;
  let fuse = (0..cfg.depth)
    .map(|l| load_ims(g, &format!("{up}.fuse.{l}"), h, 1))
    .collect::<Result<Vec<_>>>()?;
  let last = (0..cfg.depth - 1)
    .map(|l| load_ims(g, &format!("{up}.last.{l}"), h, 5))
    .collect::<Result<Vec<_>>>()?;

  let gp = format!("{up}.global");
  let g_dw_raw = load_f32(g, &format!("{gp}.dw.weight"), &[5, h])?;
  let globalatt = GlobalAttMlp {
    fc1: load_packed_linear_nobias(g, &format!("{gp}.fc1.weight"), h, h)?,
    fc1_norm: load_glob_ln(g, &format!("{gp}.fc1.norm"), h)?,
    dw: DwConv1d {
      channels: h,
      kernel: 5,
      stride: 1,
      pad: 2,
      weight: transpose_dw_weight(&g_dw_raw, h, 5),
      bias: load_f32(g, &format!("{gp}.dw.bias"), &[h])?,
      has_bias: true,
    },
    fc2: load_packed_linear_nobias(g, &format!("{gp}.fc2.weight"), h, h)?,
    fc2_norm: load_glob_ln(g, &format!("{gp}.fc2.norm"), h)?,
  };

  let uconv = UConvBlock {
    dim: d,
    hidden: h,
    depth: cfg.depth,
    proj_in: load_packed_linear(g, &format!("{up}.in.weight"), &format!("{up}.in.bias"), d, h)?,
    in_norm: load_glob_ln(g, &format!("{up}.in.norm"), h)?,
    in_prelu: load_scalar(g, &format!("{up}.in.prelu"))?,
    spp,
    globalatt,
    fuse,
    last,
    proj_out: load_packed_linear(g, &format!("{up}.out.weight"), &format!("{up}.out.bias"), h, d)?,
  };

  let ap = format!("{p}.attn");
  let heads = (0..cfg.n_head)
    .map(|hi| {
      let hp = format!("{ap}.h{hi}");
      let q_b = load_f32(g, &format!("{hp}.q.bias"), &[cfg.hid_chan])?;
      let q_t = g.tensor(&format!("{hp}.q.weight"), &[d, cfg.hid_chan])?;
      let k_b = load_f32(g, &format!("{hp}.k.bias"), &[cfg.hid_chan])?;
      let k_t = g.tensor(&format!("{hp}.k.weight"), &[d, cfg.hid_chan])?;
      let v_b = load_f32(g, &format!("{hp}.v.bias"), &[cfg.v_head])?;
      let v_t = g.tensor(&format!("{hp}.v.weight"), &[d, cfg.v_head])?;
      Ok(AttentionHead2d {
        qkv: PackedLinear::concat_tensors([(q_t, q_b), (k_t, k_b), (v_t, v_b)])?,
        q_norm_w: load_f32(g, &format!("{hp}.q.norm.weight"), &[cfg.hid_chan])?,
        q_norm_b: load_f32(g, &format!("{hp}.q.norm.bias"), &[cfg.hid_chan])?,
        q_prelu: load_scalar(g, &format!("{hp}.q.prelu"))?,
        k_norm_w: load_f32(g, &format!("{hp}.k.norm.weight"), &[cfg.hid_chan])?,
        k_norm_b: load_f32(g, &format!("{hp}.k.norm.bias"), &[cfg.hid_chan])?,
        k_prelu: load_scalar(g, &format!("{hp}.k.prelu"))?,
        v_norm_w: load_f32(g, &format!("{hp}.v.norm.weight"), &[cfg.v_head])?,
        v_norm_b: load_f32(g, &format!("{hp}.v.norm.bias"), &[cfg.v_head])?,
        v_prelu: load_scalar(g, &format!("{hp}.v.prelu"))?,
      })
    })
    .collect::<Result<Vec<_>>>()?;

  let attn = Mhsa2d {
    dim: d,
    hid_chan: cfg.hid_chan,
    v_head: cfg.v_head,
    heads,
    out_proj: load_att_block(g, &format!("{ap}.out"), d, d)?,
  };

  Ok(SeparatorPath {
    uconv,
    attn,
    norm_w: load_f32(g, &format!("{p}.norm.weight"), &[d])?,
    norm_b: load_f32(g, &format!("{p}.norm.bias"), &[d])?,
  })
}

fn load_separator(g: &Gguf, cfg: &Config) -> Result<Separator> {
  let d = cfg.embed_dim;
  let concat = ConcatBlock {
    weight: load_f32(g, "sep.concat.dw.weight", &[1, d])?,
    bias: load_f32(g, "sep.concat.dw.bias", &[d])?,
    prelu: load_scalar(g, "sep.concat.prelu")?,
  };
  Ok(Separator {
    dim: d,
    n_iter: cfg.n_iter,
    concat,
    freq_path: load_path(g, cfg, "freq")?,
    frame_path: load_path(g, cfg, "frame")?,
  })
}

fn load_dechunker(g: &Gguf, cfg: &Config) -> Result<Dechunker> {
  let d = cfg.embed_dim;
  let group_in = (2 * d) / cfg.num_sources;

  let regions = (0..cfg.regions.len())
    .map(|r| {
      let dp = format!("dechunk.{r}");
      let dw_raw = load_f32(g, &format!("{dp}.refine.dw.weight"), &[3, d])?;
      let refine = FreqRefineBlock {
        dim: d,
        dw_weight: transpose_dw_weight(&dw_raw, d, 3),
        prelu: load_scalar(g, &format!("{dp}.refine.prelu"))?,
        pw: load_packed_linear(
          g,
          &format!("{dp}.refine.pw.weight"),
          &format!("{dp}.refine.pw.bias"),
          d,
          d,
        )?,
        norm: load_glob_ln(g, &format!("{dp}.refine.norm"), d)?,
      };
      let mask_conv2 = (0..cfg.num_sources)
        .map(|s| {
          load_packed_linear(
            g,
            &format!("{dp}.mask.conv2.g{s}.weight"),
            &format!("{dp}.mask.conv2.g{s}.bias"),
            group_in,
            4,
          )
        })
        .collect::<Result<Vec<_>>>()?;
      Ok(RegionDechunker {
        refine,
        mask_prelu1: load_scalar(g, &format!("{dp}.mask.prelu1"))?,
        mask_conv1: load_packed_linear(
          g,
          &format!("{dp}.mask.conv1.weight"),
          &format!("{dp}.mask.conv1.bias"),
          d,
          2 * d,
        )?,
        mask_prelu2: load_scalar(g, &format!("{dp}.mask.prelu2"))?,
        mask_conv2,
      })
    })
    .collect::<Result<Vec<_>>>()?;

  Ok(Dechunker { dim: d, num_sources: cfg.num_sources, regions })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::gguf::tests::Builder;

  struct Lcg(u64);
  impl Lcg {
    fn next_f32(&mut self, scale: f32) -> f32 {
      self.0 =
        self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
      let u = ((self.0 >> 40) as f32) / ((1u32 << 24) as f32);
      (u * 2.0 - 1.0) * scale
    }
  }

  fn f32_bytes(rng: &mut Lcg, n: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
      out.extend_from_slice(&rng.next_f32(scale).to_le_bytes());
    }
    out
  }

  fn f16_bytes(rng: &mut Lcg, n: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
      out.extend_from_slice(&half::f16::from_f32(rng.next_f32(scale)).to_le_bytes());
    }
    out
  }

  fn ones_bytes(n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for _ in 0..n {
      out.extend_from_slice(&1.0f32.to_le_bytes());
    }
    out
  }

  fn add_lin(mut b: Builder, rng: &mut Lcg, w: &str, bias: &str, k: usize, n: usize) -> Builder {
    b = b.raw(w, &[k, n], 1, f16_bytes(rng, k * n, 0.1));
    b = b.raw(bias, &[n], 0, f32_bytes(rng, n, 0.05));
    b
  }

  fn add_gn(mut b: Builder, prefix: &str, c: usize) -> Builder {
    b = b.raw(&format!("{prefix}.weight"), &[c], 0, ones_bytes(c));
    b = b.raw(&format!("{prefix}.bias"), &[c], 0, vec![0; c * 4]);
    b
  }

  fn add_ims(mut b: Builder, rng: &mut Lcg, prefix: &str, c: usize, k: usize) -> Builder {
    for tag in ["local", "gate", "val"] {
      let bp = format!("{prefix}.{tag}");
      b = b.raw(&format!("{bp}.weight"), &[k, c], 0, f32_bytes(rng, k * c, 0.2));
      b = add_gn(b, &format!("{bp}.norm"), c);
    }
    b
  }

  fn add_att(mut b: Builder, rng: &mut Lcg, prefix: &str, k: usize, n: usize) -> Builder {
    b = add_lin(b, rng, &format!("{prefix}.weight"), &format!("{prefix}.bias"), k, n);
    b = add_gn(b, &format!("{prefix}.norm"), n);
    b = b.raw(&format!("{prefix}.prelu"), &[1], 0, 0.25f32.to_le_bytes().to_vec());
    b
  }

  fn build_synthetic_gguf(chunk_samples: usize, hop_samples: usize) -> Vec<u8> {
    build_synthetic_gguf_hidden(chunk_samples, hop_samples, 16)
  }

  fn build_synthetic_gguf_hidden(chunk_samples: usize, hop_samples: usize, h: usize) -> Vec<u8> {
    let mut rng = Lcg(0xDB57_16E8_0000_0001);
    let (d, depth, n_iter) = (12usize, 5usize, 2usize);
    let (n_head, hid_chan, v_head, max_chunks) = (4usize, 2usize, 3usize, 4usize);
    let (c1, c2) = (4usize, 8usize);
    let lstm_in = d + ENERGY_HIDDEN;
    let lstm_h = d / 2;
    let reg_starts = [0u32, 16, 32, 64];
    let reg_ends = [16u32, 32, 64, 129];

    let mut b = Builder::default()
      .str("general.architecture", "dbs_tiger")
      .u32("stt.dbs_tiger.sample_rate", 44_100)
      .u32("stt.dbs_tiger.n_fft", 256)
      .u32("stt.dbs_tiger.hop_length", 64)
      .u32("stt.dbs_tiger.win_length", 256)
      .u32("stt.dbs_tiger.num_sources", 3)
      .u32("stt.dbs_tiger.embed_dim", d as u32)
      .u32("stt.dbs_tiger.hidden_dim", h as u32)
      .u32("stt.dbs_tiger.depth", depth as u32)
      .u32("stt.dbs_tiger.n_iter", n_iter as u32)
      .u32("stt.dbs_tiger.n_head", n_head as u32)
      .u32("stt.dbs_tiger.hid_chan", hid_chan as u32)
      .u32("stt.dbs_tiger.v_head", v_head as u32)
      .u32("stt.dbs_tiger.max_chunks", max_chunks as u32)
      .u32("stt.dbs_tiger.chunk_samples", chunk_samples as u32)
      .u32("stt.dbs_tiger.hop_samples", hop_samples as u32)
      .u32s("stt.dbs_tiger.region_starts", &reg_starts)
      .u32s("stt.dbs_tiger.region_ends", &reg_ends)
      .u32s("stt.dbs_tiger.region_energy", &[1, 1, 0, 0])
      .strs("stt.dbs_tiger.stems", &["music", "sfx", "speech"]);

    b = b.raw("router.conv1.weight", &[3, 3, 2, c1], 1, f16_bytes(&mut rng, 3 * 3 * 2 * c1, 0.1));
    b = b.raw("router.conv1.bias", &[c1], 0, f32_bytes(&mut rng, c1, 0.05));
    b = b.raw("router.conv2.weight", &[3, 3, c1, c2], 1, f16_bytes(&mut rng, 3 * 3 * c1 * c2, 0.1));
    b = b.raw("router.conv2.bias", &[c2], 0, f32_bytes(&mut rng, c2, 0.05));
    b = add_lin(b, &mut rng, "router.conv3.weight", "router.conv3.bias", c2, d);
    b = add_lin(b, &mut rng, "router.energy.weight", "router.energy.bias", 3, ENERGY_HIDDEN);

    for tag in ["fwd", "bwd"] {
      b = b.raw(
        &format!("router.lstm.{tag}.w_ih"),
        &[lstm_in, 4 * lstm_h],
        1,
        f16_bytes(&mut rng, lstm_in * 4 * lstm_h, 0.1),
      );
      b = b.raw(
        &format!("router.lstm.{tag}.w_hh"),
        &[lstm_h, 4 * lstm_h],
        1,
        f16_bytes(&mut rng, lstm_h * 4 * lstm_h, 0.1),
      );
      b = b.raw(
        &format!("router.lstm.{tag}.bias"),
        &[4 * lstm_h],
        0,
        f32_bytes(&mut rng, 4 * lstm_h, 0.05),
      );
    }

    b = b.raw("router.sim.band_emb", &[d, 4], 0, f32_bytes(&mut rng, d * 4, 0.1));
    b = b.raw("router.sim.w_q", &[d, d], 1, f16_bytes(&mut rng, d * d, 0.1));
    b = b.raw("router.sim.w_k", &[d, d], 1, f16_bytes(&mut rng, d * d, 0.1));
    b = b.raw("router.sim.energy_strength", &[1], 0, 0.25f32.to_le_bytes().to_vec());

    for r in 0..4 {
      let rp = format!("router.chunker.{r}");
      let width = (reg_ends[r] - reg_starts[r]) as usize;
      for s in
        ["alpha", "beta", "gamma", "residual_scale", "boundary_pool_gain", "interior_pool_gain"]
      {
        b = b.raw(&format!("{rp}.{s}"), &[1], 0, 0.5f32.to_le_bytes().to_vec());
      }
      b = b.raw(&format!("{rp}.bias"), &[width], 0, vec![0; width * 4]);
      b = add_gn(b, &format!("{rp}.gn"), 2);
      b = add_lin(b, &mut rng, &format!("{rp}.proj.weight"), &format!("{rp}.proj.bias"), 2, d);
      b =
        add_lin(b, &mut rng, &format!("{rp}.attn0.weight"), &format!("{rp}.attn0.bias"), d, d / 2);
      b =
        add_lin(b, &mut rng, &format!("{rp}.attn2.weight"), &format!("{rp}.attn2.bias"), d / 2, 1);
    }

    b = b.raw("sep.concat.dw.weight", &[1, d], 0, f32_bytes(&mut rng, d, 0.2));
    b = b.raw("sep.concat.dw.bias", &[d], 0, f32_bytes(&mut rng, d, 0.05));
    b = b.raw("sep.concat.prelu", &[1], 0, 0.25f32.to_le_bytes().to_vec());

    for path in ["freq", "frame"] {
      let up = format!("sep.{path}.uconv");
      b = add_lin(b, &mut rng, &format!("{up}.in.weight"), &format!("{up}.in.bias"), d, h);
      b = add_gn(b, &format!("{up}.in.norm"), h);
      b = b.raw(&format!("{up}.in.prelu"), &[1], 0, 0.25f32.to_le_bytes().to_vec());
      for l in 0..depth {
        b = b.raw(&format!("{up}.spp.{l}.weight"), &[5, h], 0, f32_bytes(&mut rng, 5 * h, 0.1));
        b = b.raw(&format!("{up}.spp.{l}.bias"), &[h], 0, f32_bytes(&mut rng, h, 0.05));
        b = add_gn(b, &format!("{up}.spp.{l}.norm"), h);
        b = add_ims(b, &mut rng, &format!("{up}.fuse.{l}"), h, 1);
      }
      let gp = format!("{up}.global");
      b = b.raw(&format!("{gp}.fc1.weight"), &[h, h], 1, f16_bytes(&mut rng, h * h, 0.1));
      b = add_gn(b, &format!("{gp}.fc1.norm"), h);
      b = b.raw(&format!("{gp}.dw.weight"), &[5, h], 0, f32_bytes(&mut rng, 5 * h, 0.1));
      b = b.raw(&format!("{gp}.dw.bias"), &[h], 0, f32_bytes(&mut rng, h, 0.05));
      b = b.raw(&format!("{gp}.fc2.weight"), &[h, h], 1, f16_bytes(&mut rng, h * h, 0.1));
      b = add_gn(b, &format!("{gp}.fc2.norm"), h);
      for l in 0..depth - 1 {
        b = add_ims(b, &mut rng, &format!("{up}.last.{l}"), h, 5);
      }
      b = add_lin(b, &mut rng, &format!("{up}.out.weight"), &format!("{up}.out.bias"), h, d);

      let ap = format!("sep.{path}.attn");
      for hi in 0..n_head {
        let hp = format!("{ap}.h{hi}");
        b = add_att(b, &mut rng, &format!("{hp}.q"), d, hid_chan);
        b = add_att(b, &mut rng, &format!("{hp}.k"), d, hid_chan);
        b = add_att(b, &mut rng, &format!("{hp}.v"), d, v_head);
      }
      b = add_att(b, &mut rng, &format!("{ap}.out"), d, d);
      b = add_gn(b, &format!("sep.{path}.norm"), d);
    }

    let group_in = (2 * d) / 3;
    for r in 0..4 {
      let dp = format!("dechunk.{r}");
      b = b.raw(&format!("{dp}.refine.dw.weight"), &[3, d], 0, f32_bytes(&mut rng, 3 * d, 0.1));
      b = b.raw(&format!("{dp}.refine.prelu"), &[1], 0, 0.25f32.to_le_bytes().to_vec());
      b = add_lin(
        b,
        &mut rng,
        &format!("{dp}.refine.pw.weight"),
        &format!("{dp}.refine.pw.bias"),
        d,
        d,
      );
      b = add_gn(b, &format!("{dp}.refine.norm"), d);
      b = b.raw(&format!("{dp}.mask.prelu1"), &[1], 0, 0.25f32.to_le_bytes().to_vec());
      b = add_lin(
        b,
        &mut rng,
        &format!("{dp}.mask.conv1.weight"),
        &format!("{dp}.mask.conv1.bias"),
        d,
        2 * d,
      );
      b = b.raw(&format!("{dp}.mask.prelu2"), &[1], 0, 0.25f32.to_le_bytes().to_vec());
      for s in 0..3 {
        b = add_lin(
          b,
          &mut rng,
          &format!("{dp}.mask.conv2.g{s}.weight"),
          &format!("{dp}.mask.conv2.g{s}.bias"),
          group_in,
          4,
        );
      }
    }

    b.build()
  }

  fn load_from_bytes(name: &str, bytes: Vec<u8>) -> Result<DbsTiger> {
    let path = std::env::temp_dir().join(format!("wavo-dbs-{}-{name}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let res = DbsTiger::load(&path);
    let _ = std::fs::remove_file(&path);
    res
  }

  #[test]
  fn default_regions_cover_1025_bins_contiguously() {
    let mut next = 0;
    for &(s, e, _) in &DEFAULT_REGIONS {
      assert_eq!(s, next);
      assert!(e > s);
      next = e;
    }
    assert_eq!(next, 1025);
    assert_eq!(DEFAULT_REGIONS.len() * 32, 128);
  }

  #[test]
  fn synthetic_end_to_end_consistency_silence_and_ola() {
    let model = load_from_bytes("e2e", build_synthetic_gguf(1024, 512)).unwrap();

    // Empty input.
    let empty = model.separate(&[]);
    assert!(empty.iter().all(Vec::is_empty));

    // Silence produces finite non-NaN stems of exact length.
    let silence = vec![0.0f32; 600];
    let sil_out = model.separate(&silence);
    for stem in &sil_out {
      assert_eq!(stem.len(), silence.len());
      assert!(stem.iter().all(|&v| v.is_finite() && v == 0.0));
    }

    // Single chunk mixture consistency and exact length.
    let signal: Vec<f32> =
      (0..777).map(|i| 0.35 * (i as f32 * 0.13).sin() + 0.2 * (i as f32 * 0.41).cos()).collect();
    let stems = model.separate_chunk(&signal);
    for stem in &stems {
      assert_eq!(stem.len(), signal.len());
      assert!(stem.iter().all(|&v| v.is_finite()));
    }
    let max_err = signal
      .iter()
      .enumerate()
      .map(|(i, &x)| (stems[0][i] + stems[1][i] + stems[2][i] - x).abs())
      .fold(0.0f32, f32::max);
    assert!(max_err < 1e-4, "mixture consistency error {max_err} too large");

    // Multi-chunk crossfaded OLA consistency across single-chunk, exact-multiple, and ragged
    // lengths.
    for &len in &[777usize, 1024, 1800, 2048, 2500] {
      let sig: Vec<f32> =
        (0..len).map(|i| 0.3 * (i as f32 * 0.07).sin() + 0.25 * (i as f32 * 0.29).cos()).collect();
      let ola = model.separate(&sig);
      for stem in &ola {
        assert_eq!(stem.len(), len);
        assert!(stem.iter().all(|&v| v.is_finite()));
      }
      let ola_err = sig
        .iter()
        .enumerate()
        .map(|(i, &x)| (ola[0][i] + ola[1][i] + ola[2][i] - x).abs())
        .fold(0.0f32, f32::max);
      assert!(ola_err < 1e-4, "OLA mixture consistency error for len={len}: {ola_err}");
    }

    // Verify exact raised-cosine blending inside overlap [512, 1024) of a ragged clip.
    let long_sig: Vec<f32> =
      (0..1800).map(|i| 0.3 * (i as f32 * 0.07).sin() + 0.25 * (i as f32 * 0.29).cos()).collect();
    let ola = model.separate(&long_sig);
    let w0 = model.separate_chunk(&long_sig[0..1024]);
    let w1 = model.separate_chunk(&long_sig[512..1536]);
    let plan = OlaPlan::new(long_sig.len(), 1024, 512);
    for i in 512..1024 {
      let w_in = plan.fade[i - 512];
      let w_out = 1.0 - w_in;
      for s in 0..3 {
        let want = w_out * w0[s][i] + w_in * w1[s][i - 512];
        assert!(
          (ola[s][i] - want).abs() < 1e-6,
          "OLA mismatch at stem={s} sample={i}: got {}, want {want}",
          ola[s][i]
        );
      }
    }
  }

  #[test]
  fn ola_plan_reconstructs_and_smooths_across_lengths() {
    let cases: &[(usize, usize, &[usize])] = &[
      (264_600, 132_300, &[264_601, 396_900, 529_200, 529_217]),
      (100, 75, &[101, 175, 200, 263]),
      (100, 30, &[101, 130, 200, 350]),
      (101, 50, &[102, 151, 202, 277]),
      (100, 100, &[101, 200, 250]),
    ];
    for &(chunk, hop, lengths) in cases {
      for &total in lengths {
        let starts = ola_starts(total, chunk, hop);
        let n_win = starts.len();
        let mut plan = OlaPlan::new(total, chunk, hop);
        let ones = vec![1.0f32; chunk];
        let mut acc = [vec![0.0f32; total]];
        for (w_idx, &pos) in starts.iter().enumerate() {
          let valid = (total - pos).min(chunk);
          plan.accumulate(&mut acc[0], &ones, pos, valid, w_idx, n_win);
          plan.accumulate_weight(pos, valid, w_idx, n_win);
        }
        plan.normalize(&mut acc);
        let max_err = acc[0].iter().map(|&v| (v - 1.0).abs()).fold(0.0f32, f32::max);
        assert!(
          max_err < 1e-6,
          "unity failed for total={total} chunk={chunk} hop={hop}: {max_err}"
        );
      }
    }

    // Seam smoothness: a step from 0.0 (chunk 0) to 1.0 (chunk 1) must transition smoothly.
    let (chunk, hop, total) = (1024usize, 512usize, 1800usize);
    let starts = ola_starts(total, chunk, hop);
    let n_win = starts.len();
    let mut plan = OlaPlan::new(total, chunk, hop);
    let mut acc = [vec![0.0f32; total]];
    for (w_idx, &pos) in starts.iter().enumerate() {
      let valid = (total - pos).min(chunk);
      let src = vec![if w_idx == 0 { 0.0f32 } else { 1.0f32 }; chunk];
      plan.accumulate(&mut acc[0], &src, pos, valid, w_idx, n_win);
      plan.accumulate_weight(pos, valid, w_idx, n_win);
    }
    plan.normalize(&mut acc);
    let max_step = acc[0].windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
    assert!(max_step < 0.004, "crossfaded seam step too large: {max_step}");
    assert_eq!(acc[0][0], 0.0);
    assert!((acc[0][total - 1] - 1.0).abs() < 1e-6);
  }

  #[test]
  fn separate_speech_matches_separate_stem_2() {
    let model = load_from_bytes("speech", build_synthetic_gguf(1024, 512)).unwrap();

    assert!(model.separate_speech(&[]).is_empty());

    let silence = vec![0.0f32; 600];
    let sil_speech = model.separate_speech(&silence);
    assert_eq!(sil_speech.len(), silence.len());
    assert!(sil_speech.iter().all(|&v| v.is_finite() && v == 0.0));

    for &len in &[1usize, 600, 1024, 1800, 2500] {
      let sig: Vec<f32> =
        (0..len).map(|i| 0.3 * (i as f32 * 0.09).sin() + 0.2 * (i as f32 * 0.31).cos()).collect();
      let all = model.separate(&sig);
      let speech = model.separate_speech(&sig);
      assert_eq!(speech.len(), len);
      let max_err = speech
        .iter()
        .zip(&all[dechunker::SPEECH_STEM])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
      assert!(max_err < 1e-6, "separate_speech mismatch for len={len}: max_err={max_err}");
    }
  }

  #[test]
  fn packed_linear_tensor_packing_matches_row_major() {
    let mut rng = Lcg(0xC0FF_EE42_1234_5678);
    let k = 32usize;
    let n_a = 7usize;
    let n_b = 13usize;
    let n_c = 5usize;
    let n_tot = n_a + n_b + n_c;

    let f16_raw: Vec<half::f16> =
      (0..n_a * k).map(|_| half::f16::from_f32(rng.next_f32(0.5))).collect();
    let f16_f32: Vec<f32> = f16_raw.iter().map(|v| v.to_f32()).collect();
    let f16_bytes: Vec<u8> = f16_raw.iter().flat_map(|v| v.to_le_bytes()).collect();

    let f32_vals: Vec<f32> = (0..n_b * k).map(|_| rng.next_f32(0.5)).collect();
    let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Synthesize valid Q8_0 blocks (scale f16 = 0.25, 32 i8 quants per block).
    let scale = half::f16::from_f32(0.25);
    let mut q8_bytes = Vec::with_capacity(n_c * 34);
    let mut q8_f32 = Vec::with_capacity(n_c * k);
    for r in 0..n_c {
      q8_bytes.extend_from_slice(&scale.to_le_bytes());
      for j in 0..k {
        let q = (((r * 17 + j * 7) % 201) as i32 - 100) as i8;
        q8_bytes.push(q as u8);
        q8_f32.push(q as f32 * scale.to_f32());
      }
    }

    let b_a: Vec<f32> = (0..n_a).map(|_| rng.next_f32(0.2)).collect();
    let b_b: Vec<f32> = (0..n_b).map(|_| rng.next_f32(0.2)).collect();
    let b_c: Vec<f32> = (0..n_c).map(|_| rng.next_f32(0.2)).collect();

    let bytes = Builder::default()
      .raw("w_f16", &[k, n_a], 1, f16_bytes)
      .raw("w_f32", &[k, n_b], 0, f32_bytes)
      .raw("w_q8", &[k, n_c], 8, q8_bytes)
      .build();
    let path = std::env::temp_dir().join(format!("wavo-dbs-{}-pack.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let g = Gguf::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    // Single tensor packing for F16, F32, and Q8_0.
    let p_f16 =
      PackedLinear::from_tensor_with_bias(g.tensor("w_f16", &[k, n_a]).unwrap(), b_a.clone())
        .unwrap();
    let r_f16 = PackedLinear::from_row_major(&f16_f32, k, n_a, b_a.clone());
    assert_eq!(p_f16.panels, r_f16.panels);
    assert_eq!(p_f16.bias, r_f16.bias);

    let p_f32 =
      PackedLinear::from_tensor_with_bias(g.tensor("w_f32", &[k, n_b]).unwrap(), b_b.clone())
        .unwrap();
    let r_f32 = PackedLinear::from_row_major(&f32_vals, k, n_b, b_b.clone());
    assert_eq!(p_f32.panels, r_f32.panels);
    assert_eq!(p_f32.bias, r_f32.bias);

    let p_q8 =
      PackedLinear::from_tensor_with_bias(g.tensor("w_q8", &[k, n_c]).unwrap(), b_c.clone())
        .unwrap();
    let r_q8 = PackedLinear::from_row_major(&q8_f32, k, n_c, b_c.clone());
    assert_eq!(p_q8.panels, r_q8.panels);
    assert_eq!(p_q8.bias, r_q8.bias);

    // Cross-panel concat across mixed types (7 + 13 + 5 = 25 rows spanning 2 NR=16 panels).
    let got_cat = PackedLinear::concat_tensors([
      (g.tensor("w_f16", &[k, n_a]).unwrap(), b_a.clone()),
      (g.tensor("w_f32", &[k, n_b]).unwrap(), b_b.clone()),
      (g.tensor("w_q8", &[k, n_c]).unwrap(), b_c.clone()),
    ])
    .unwrap();
    let mut all_w = Vec::with_capacity(n_tot * k);
    all_w.extend_from_slice(&f16_f32);
    all_w.extend_from_slice(&f32_vals);
    all_w.extend_from_slice(&q8_f32);
    let mut all_b = Vec::with_capacity(n_tot);
    all_b.extend_from_slice(&b_a);
    all_b.extend_from_slice(&b_b);
    all_b.extend_from_slice(&b_c);
    let want_cat = PackedLinear::from_row_major(&all_w, k, n_tot, all_b);
    assert_eq!(got_cat.panels, want_cat.panels);
    assert_eq!(got_cat.bias, want_cat.bias);
  }

  #[test]
  fn synthetic_gpu_matches_cpu() {
    let bytes = build_synthetic_gguf_hidden(1024, 512, 64);
    let path =
      std::env::temp_dir().join(format!("wavo-dbs-{}-gpu-parity.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let cpu = DbsTiger::load(&path).unwrap();
    let gpu = DbsTiger::load_gpu(&path, true, None).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(matches!(gpu.separator, SepBackend::Gpu(_)));

    let fb_path =
      std::env::temp_dir().join(format!("wavo-dbs-{}-gpu-fallback.gguf", std::process::id()));
    std::fs::write(&fb_path, build_synthetic_gguf_hidden(1024, 512, 16)).unwrap();
    let fallback = DbsTiger::load_gpu(&fb_path, true, None).unwrap();
    let _ = std::fs::remove_file(&fb_path);
    assert!(matches!(fallback.separator, SepBackend::Cpu(_)));

    let signal: Vec<f32> =
      (0..777).map(|i| 0.35 * (i as f32 * 0.13).sin() + 0.2 * (i as f32 * 0.41).cos()).collect();
    let want = cpu.separate_chunk(&signal);
    let got = gpu.separate_chunk(&signal);
    for s in 0..3 {
      assert_eq!(got[s].len(), want[s].len());
      let max_err = got[s].iter().zip(&want[s]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
      assert!(max_err < 1e-4, "GPU vs CPU mismatch on stem {s}: max_err={max_err}");
    }
    let gpu_speech = gpu.separate_speech(&signal);
    let sp_err = gpu_speech
      .iter()
      .zip(&got[dechunker::SPEECH_STEM])
      .map(|(a, b)| (a - b).abs())
      .fold(0.0f32, f32::max);
    assert!(sp_err < 1e-6, "GPU separate_speech mismatch: max_err={sp_err}");
    let mix_err = signal
      .iter()
      .enumerate()
      .map(|(i, &x)| (got[0][i] + got[1][i] + got[2][i] - x).abs())
      .fold(0.0f32, f32::max);
    assert!(mix_err < 1e-4, "GPU mixture consistency error {mix_err}");
  }

  #[test]
  fn gguf_validation_rejects_bad_headers() {
    let wrong_arch = Builder::default().str("general.architecture", "gigaam").build();
    assert!(load_from_bytes("bad-arch", wrong_arch).is_err());

    let bad_regions = Builder::default()
      .str("general.architecture", "dbs_tiger")
      .u32("stt.dbs_tiger.sample_rate", 44_100)
      .u32("stt.dbs_tiger.n_fft", 256)
      .u32("stt.dbs_tiger.hop_length", 64)
      .u32("stt.dbs_tiger.win_length", 256)
      .u32("stt.dbs_tiger.num_sources", 3)
      .u32("stt.dbs_tiger.embed_dim", 12)
      .u32("stt.dbs_tiger.hidden_dim", 16)
      .u32("stt.dbs_tiger.depth", 5)
      .u32("stt.dbs_tiger.n_iter", 2)
      .u32("stt.dbs_tiger.n_head", 4)
      .u32("stt.dbs_tiger.hid_chan", 2)
      .u32("stt.dbs_tiger.v_head", 3)
      .u32("stt.dbs_tiger.max_chunks", 4)
      .u32("stt.dbs_tiger.chunk_samples", 1024)
      .u32("stt.dbs_tiger.hop_samples", 512)
      .u32s("stt.dbs_tiger.region_starts", &[0, 20])
      .u32s("stt.dbs_tiger.region_ends", &[16, 129])
      .u32s("stt.dbs_tiger.region_energy", &[1, 0])
      .strs("stt.dbs_tiger.stems", &["music", "sfx", "speech"])
      .build();
    assert!(load_from_bytes("bad-regions", bad_regions).is_err());

    let bad_attn = Builder::default()
      .str("general.architecture", "dbs_tiger")
      .u32("stt.dbs_tiger.sample_rate", 44_100)
      .u32("stt.dbs_tiger.n_fft", 256)
      .u32("stt.dbs_tiger.hop_length", 64)
      .u32("stt.dbs_tiger.win_length", 256)
      .u32("stt.dbs_tiger.num_sources", 3)
      .u32("stt.dbs_tiger.embed_dim", 12)
      .u32("stt.dbs_tiger.hidden_dim", 16)
      .u32("stt.dbs_tiger.depth", 5)
      .u32("stt.dbs_tiger.n_iter", 2)
      .u32("stt.dbs_tiger.n_head", 4)
      .u32("stt.dbs_tiger.hid_chan", 2)
      .u32("stt.dbs_tiger.v_head", 5) // 4 * 5 != 12
      .u32("stt.dbs_tiger.max_chunks", 4)
      .u32("stt.dbs_tiger.chunk_samples", 1024)
      .u32("stt.dbs_tiger.hop_samples", 512)
      .u32s("stt.dbs_tiger.region_starts", &[0, 16, 32, 64])
      .u32s("stt.dbs_tiger.region_ends", &[16, 32, 64, 129])
      .u32s("stt.dbs_tiger.region_energy", &[1, 1, 0, 0])
      .strs("stt.dbs_tiger.stems", &["music", "sfx", "speech"])
      .build();
    assert!(load_from_bytes("bad-attn", bad_attn).is_err());

    let bad_n_fft = Builder::default()
      .str("general.architecture", "dbs_tiger")
      .u32("stt.dbs_tiger.sample_rate", 44_100)
      .u32("stt.dbs_tiger.n_fft", 300) // not power of two
      .u32("stt.dbs_tiger.hop_length", 64)
      .u32("stt.dbs_tiger.win_length", 300)
      .u32("stt.dbs_tiger.num_sources", 3)
      .u32("stt.dbs_tiger.embed_dim", 12)
      .u32("stt.dbs_tiger.hidden_dim", 16)
      .u32("stt.dbs_tiger.depth", 5)
      .u32("stt.dbs_tiger.n_iter", 2)
      .u32("stt.dbs_tiger.n_head", 4)
      .u32("stt.dbs_tiger.hid_chan", 2)
      .u32("stt.dbs_tiger.v_head", 3)
      .u32("stt.dbs_tiger.max_chunks", 4)
      .u32("stt.dbs_tiger.chunk_samples", 1024)
      .u32("stt.dbs_tiger.hop_samples", 512)
      .u32s("stt.dbs_tiger.region_starts", &[0, 16, 32, 64])
      .u32s("stt.dbs_tiger.region_ends", &[16, 32, 64, 129])
      .u32s("stt.dbs_tiger.region_energy", &[1, 1, 0, 0])
      .strs("stt.dbs_tiger.stems", &["music", "sfx", "speech"])
      .build();
    assert!(load_from_bytes("bad-nfft", bad_n_fft).is_err());

    let bad_stems = Builder::default()
      .str("general.architecture", "dbs_tiger")
      .u32("stt.dbs_tiger.sample_rate", 44_100)
      .u32("stt.dbs_tiger.n_fft", 256)
      .u32("stt.dbs_tiger.hop_length", 64)
      .u32("stt.dbs_tiger.win_length", 256)
      .u32("stt.dbs_tiger.num_sources", 3)
      .u32("stt.dbs_tiger.embed_dim", 12)
      .u32("stt.dbs_tiger.hidden_dim", 16)
      .u32("stt.dbs_tiger.depth", 5)
      .u32("stt.dbs_tiger.n_iter", 2)
      .u32("stt.dbs_tiger.n_head", 4)
      .u32("stt.dbs_tiger.hid_chan", 2)
      .u32("stt.dbs_tiger.v_head", 3)
      .u32("stt.dbs_tiger.max_chunks", 4)
      .u32("stt.dbs_tiger.chunk_samples", 1024)
      .u32("stt.dbs_tiger.hop_samples", 512)
      .u32s("stt.dbs_tiger.region_starts", &[0, 16, 32, 64])
      .u32s("stt.dbs_tiger.region_ends", &[16, 32, 64, 129])
      .u32s("stt.dbs_tiger.region_energy", &[1, 1, 0, 0])
      .strs("stt.dbs_tiger.stems", &["vocals", "drums", "other"])
      .build();
    assert!(load_from_bytes("bad-stems", bad_stems).is_err());
  }
}
