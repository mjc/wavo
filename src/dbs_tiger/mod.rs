// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Standalone pure-Rust CPU reference prototype for `JusperLee/DBS-TIGER-DnR` soundtrack
//! separation (`[music, sfx, speech]` at 44.1 kHz mono).
//!
//! Internal module only — not yet exposed in the public API, CLI, or `hub::MODELS`.

mod dechunker;
mod router;
mod separator;
mod stft;

use std::path::Path;

use dechunker::{Dechunker, FreqRefineBlock, NUM_SOURCES};
use router::{Conv2d, ENERGY_HIDDEN, LstmDir, RegionSpec, Router};
use separator::{
  AttentionHead2d, ConcatBlock, DwConv1d, DwConvNorm, GlobLn, InjectionMultiSum, Mhsa2d, Separator,
  SeparatorPath, UConvBlock,
};
use stft::{StftConfig, StftPlan};

use crate::cpu::gemm::Linear;
use crate::error::{Result, bail};
use crate::gguf::Gguf;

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

/// Pure-Rust CPU runtime for DBS-TIGER-DnR.
pub struct DbsTiger {
  pub config: Config,
  stft: StftPlan,
  router: Router,
  separator: Separator,
  dechunker: Dechunker,
}

impl DbsTiger {
  /// Loads and validates a `general.architecture = "dbs_tiger"` GGUF file.
  pub fn load(path: impl AsRef<Path>) -> Result<Self> {
    let g = Gguf::open(path.as_ref())?;
    Self::from_gguf(&g)
  }

  /// Loads and validates from an already-opened [`Gguf`].
  pub fn from_gguf(g: &Gguf) -> Result<Self> {
    let cfg = read_config(g)?;
    let stft = StftPlan::new(cfg.stft);
    let router = load_router(g, &cfg)?;
    let separator = load_separator(g, &cfg)?;
    let dechunker = load_dechunker(g, &cfg)?;
    Ok(Self { config: cfg, stft, router, separator, dechunker })
  }

  /// Separates a single chunk of mono PCM samples into `[music, sfx, speech]`, each matching
  /// `pcm.len()`.
  pub fn separate_chunk(&self, pcm: &[f32]) -> [Vec<f32>; NUM_SOURCES] {
    let len = pcm.len();
    if len == 0 {
      return [Vec::new(), Vec::new(), Vec::new()];
    }
    let spec = self.stft.stft(pcm);
    let routed = self.router.forward(&spec);
    let separated = self.separator.forward(&routed.tokens, routed.total_chunks, spec.n_frames);
    let stem_specs = self.dechunker.forward(&separated, &routed.partitions, &spec);
    [
      self.stft.istft(&stem_specs[0], len),
      self.stft.istft(&stem_specs[1], len),
      self.stft.istft(&stem_specs[2], len),
    ]
  }

  /// Separates mono PCM of arbitrary length using uniform rectangular overlap-add
  /// (`chunk_samples = 264_600` / 6.0 s, `hop_samples = 132_300` / 3.0 s by default, no
  /// crossfade). Returns `[music, sfx, speech]`, each strictly matching `pcm.len()`.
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

    let mut acc = [vec![0.0f32; total], vec![0.0f32; total], vec![0.0f32; total]];
    let mut weight = vec![0.0f32; total];

    let mut pos = 0usize;
    loop {
      let end = (pos + chunk).min(total);
      let stems = self.separate_chunk(&pcm[pos..end]);
      for s in 0..NUM_SOURCES {
        for (dst, &v) in acc[s][pos..end].iter_mut().zip(&stems[s]) {
          *dst += v;
        }
      }
      for w in &mut weight[pos..end] {
        *w += 1.0;
      }
      if end == total {
        break;
      }
      pos += hop;
    }

    for stem in &mut acc {
      for (v, &w) in stem.iter_mut().zip(&weight) {
        *v /= w;
      }
    }
    acc
  }
}

fn read_u32(g: &Gguf, key: &str) -> Result<usize> {
  Ok(g.get::<u32>(key)? as usize)
}

fn read_config(g: &Gguf) -> Result<Config> {
  g.check("general.architecture", &["dbs_tiger"])?;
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

fn load_f32(g: &Gguf, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
  g.tensor(name, dims)?.to_f32()
}

fn load_scalar(g: &Gguf, name: &str) -> Result<f32> {
  Ok(load_f32(g, name, &[1])?[0])
}

fn load_linear(g: &Gguf, w_name: &str, b_name: &str, k: usize, n: usize) -> Result<Linear> {
  let bias = load_f32(g, b_name, &[n])?;
  let w = g.tensor(w_name, &[k, n])?;
  Linear::new(&[w], bias)
}

fn load_glob_ln(g: &Gguf, prefix: &str, c: usize) -> Result<GlobLn> {
  let weight = load_f32(g, &format!("{prefix}.weight"), &[c])?;
  let bias = load_f32(g, &format!("{prefix}.bias"), &[c])?;
  Ok(GlobLn { weight, bias })
}

fn load_dw_conv_norm(
  g: &Gguf,
  prefix: &str,
  c: usize,
  kernel: usize,
  stride: usize,
) -> Result<DwConvNorm> {
  let weight = load_f32(g, &format!("{prefix}.dw.weight"), &[kernel, c])?;
  let bias = load_f32(g, &format!("{prefix}.dw.bias"), &[c])?;
  let norm = load_glob_ln(g, &format!("{prefix}.norm"), c)?;
  Ok(DwConvNorm {
    conv: DwConv1d { channels: c, kernel, stride, pad: kernel / 2, weight, bias },
    norm,
  })
}

fn load_ims(g: &Gguf, prefix: &str, c: usize) -> Result<InjectionMultiSum> {
  let load_branch = |tag: &str| -> Result<DwConvNorm> {
    let bp = format!("{prefix}.{tag}");
    let weight = load_f32(g, &format!("{bp}.weight"), &[1, c])?;
    let bias = load_f32(g, &format!("{bp}.bias"), &[c])?;
    let norm = load_glob_ln(g, &format!("{bp}.norm"), c)?;
    Ok(DwConvNorm {
      conv: DwConv1d { channels: c, kernel: 1, stride: 1, pad: 0, weight, bias },
      norm,
    })
  };
  Ok(InjectionMultiSum {
    local: load_branch("local")?,
    gate: load_branch("gate")?,
    val: load_branch("val")?,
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
  let conv1 = Conv2d {
    out_ch: c1_out,
    in_ch: 2,
    kh: 3,
    kw: 3,
    stride_t: 1,
    stride_f: 2,
    pad_t: 1,
    pad_f: 1,
    weight: load_f32(g, "router.conv1.weight", &[3, 3, 2, c1_out])?,
    bias: load_f32(g, "router.conv1.bias", &[c1_out])?,
  };

  let c2_dims = g.dims("router.conv2.weight")?;
  if c2_dims.len() != 4 || c2_dims[0] != 3 || c2_dims[1] != 3 || c2_dims[2] != c1_out {
    bail!("router.conv2.weight shape {c2_dims:?}, expected [3, 3, {c1_out}, out_ch]");
  }
  let c2_out = c2_dims[3];
  let conv2 = Conv2d {
    out_ch: c2_out,
    in_ch: c1_out,
    kh: 3,
    kw: 3,
    stride_t: 1,
    stride_f: 2,
    pad_t: 1,
    pad_f: 1,
    weight: load_f32(g, "router.conv2.weight", &[3, 3, c1_out, c2_out])?,
    bias: load_f32(g, "router.conv2.bias", &[c2_out])?,
  };

  let conv3 = load_linear(g, "router.conv3.weight", "router.conv3.bias", c2_out, d)?;
  let energy_proj = load_linear(g, "router.energy.weight", "router.energy.bias", 3, ENERGY_HIDDEN)?;

  let load_dir = |tag: &str| -> Result<LstmDir> {
    let bias = load_f32(g, &format!("router.lstm.{tag}.bias"), &[4 * lstm_h])?;
    let w_ih_t = g.tensor(&format!("router.lstm.{tag}.w_ih"), &[lstm_in, 4 * lstm_h])?;
    let w_hh_t = g.tensor(&format!("router.lstm.{tag}.w_hh"), &[lstm_h, 4 * lstm_h])?;
    Ok(LstmDir {
      input_size: lstm_in,
      hidden_size: lstm_h,
      w_ih: Linear::new(&[w_ih_t], bias)?,
      w_hh: Linear::new(&[w_hh_t], Vec::new())?,
    })
  };

  let lw = load_f32(g, "router.chunker.logit_weight", &[4])?;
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
    sim_q: load_linear(g, "router.sim.w_q", "router.sim.b_q", d, d)?,
    sim_k: load_linear(g, "router.sim.w_k", "router.sim.b_k", d, d)?,
    energy_strength: load_scalar(g, "router.sim.energy_strength")?,
    chunker_gn_w: load_f32(g, "router.chunker.gn.weight", &[2])?,
    chunker_gn_b: load_f32(g, "router.chunker.gn.bias", &[2])?,
    chunker_proj: load_linear(g, "router.chunker.proj.weight", "router.chunker.proj.bias", 2, d)?,
    logit_weight: [lw[0], lw[1], lw[2], lw[3]],
    logit_bias: load_scalar(g, "router.chunker.logit_bias")?,
  })
}

fn load_path(g: &Gguf, cfg: &Config, name: &str) -> Result<SeparatorPath> {
  let d = cfg.embed_dim;
  let h = cfg.hidden_dim;
  let p = format!("sep.{name}");
  let up = format!("{p}.uconv");

  let spp = (0..cfg.depth)
    .map(|l| load_dw_conv_norm(g, &format!("{up}.spp.{l}"), h, 5, if l == 0 { 1 } else { 2 }))
    .collect::<Result<Vec<_>>>()?;
  let fuse = (0..cfg.depth)
    .map(|l| load_ims(g, &format!("{up}.fuse.{l}"), h))
    .collect::<Result<Vec<_>>>()?;
  let last = (0..cfg.depth - 1)
    .map(|l| load_ims(g, &format!("{up}.last.{l}"), h))
    .collect::<Result<Vec<_>>>()?;

  let uconv = UConvBlock {
    dim: d,
    hidden: h,
    depth: cfg.depth,
    proj_in: load_linear(g, &format!("{up}.in.weight"), &format!("{up}.in.bias"), d, h)?,
    in_norm: load_glob_ln(g, &format!("{up}.in.norm"), h)?,
    in_prelu: load_scalar(g, &format!("{up}.in.prelu"))?,
    spp,
    fuse,
    last,
    proj_out: load_linear(g, &format!("{up}.out.weight"), &format!("{up}.out.bias"), h, d)?,
    out_norm: load_glob_ln(g, &format!("{up}.out.norm"), d)?,
  };

  let ap = format!("{p}.attn");
  let heads = (0..cfg.n_head)
    .map(|hi| {
      let hp = format!("{ap}.h{hi}");
      Ok(AttentionHead2d {
        q: load_linear(g, &format!("{hp}.q.weight"), &format!("{hp}.q.bias"), d, cfg.hid_chan)?,
        k: load_linear(g, &format!("{hp}.k.weight"), &format!("{hp}.k.bias"), d, cfg.hid_chan)?,
        v: load_linear(g, &format!("{hp}.v.weight"), &format!("{hp}.v.bias"), d, cfg.v_head)?,
      })
    })
    .collect::<Result<Vec<_>>>()?;

  let attn = Mhsa2d {
    dim: d,
    n_head: cfg.n_head,
    hid_chan: cfg.hid_chan,
    v_head: cfg.v_head,
    in_norm_w: load_f32(g, &format!("{ap}.in_norm.weight"), &[d])?,
    in_norm_b: load_f32(g, &format!("{ap}.in_norm.bias"), &[d])?,
    heads,
    out_proj: load_linear(g, &format!("{ap}.out.weight"), &format!("{ap}.out.bias"), d, d)?,
    out_prelu: load_scalar(g, &format!("{ap}.out.prelu"))?,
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

  let refine = FreqRefineBlock {
    dim: d,
    dw_weight: load_f32(g, "dechunk.refine.dw.weight", &[3, d])?,
    dw_bias: load_f32(g, "dechunk.refine.dw.bias", &[d])?,
    prelu: load_scalar(g, "dechunk.refine.prelu")?,
    pw: load_linear(g, "dechunk.refine.pw.weight", "dechunk.refine.pw.bias", d, d)?,
    norm: load_glob_ln(g, "dechunk.refine.norm", d)?,
  };

  let mask_conv2 = (0..cfg.num_sources)
    .map(|s| {
      load_linear(
        g,
        &format!("dechunk.mask.conv2.g{s}.weight"),
        &format!("dechunk.mask.conv2.g{s}.bias"),
        group_in,
        4,
      )
    })
    .collect::<Result<Vec<_>>>()?;

  Ok(Dechunker {
    dim: d,
    num_sources: cfg.num_sources,
    ema_logit: load_f32(g, "dechunk.ema_logit", &[d])?,
    refine,
    mask_prelu1: load_scalar(g, "dechunk.mask.prelu1")?,
    mask_conv1: load_linear(g, "dechunk.mask.conv1.weight", "dechunk.mask.conv1.bias", d, 2 * d)?,
    mask_prelu2: load_scalar(g, "dechunk.mask.prelu2")?,
    mask_conv2,
  })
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

  fn add_ims(mut b: Builder, rng: &mut Lcg, prefix: &str, c: usize) -> Builder {
    for tag in ["local", "gate", "val"] {
      let bp = format!("{prefix}.{tag}");
      b = b.raw(&format!("{bp}.weight"), &[1, c], 0, f32_bytes(rng, c, 0.2));
      b = b.raw(&format!("{bp}.bias"), &[c], 0, f32_bytes(rng, c, 0.05));
      b = add_gn(b, &format!("{bp}.norm"), c);
    }
    b
  }

  fn build_synthetic_gguf(chunk_samples: usize, hop_samples: usize) -> Vec<u8> {
    let mut rng = Lcg(0xDB57_16E8_0000_0001);
    let (d, h, depth, n_iter) = (12usize, 16usize, 5usize, 2usize);
    let (n_head, hid_chan, v_head, max_chunks) = (4usize, 2usize, 3usize, 4usize);
    let (c1, c2) = (4usize, 8usize);
    let lstm_in = d + ENERGY_HIDDEN;
    let lstm_h = d / 2;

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
      .u32s("stt.dbs_tiger.region_starts", &[0, 16, 32, 64])
      .u32s("stt.dbs_tiger.region_ends", &[16, 32, 64, 129])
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
    b = add_lin(b, &mut rng, "router.sim.w_q", "router.sim.b_q", d, d);
    b = add_lin(b, &mut rng, "router.sim.w_k", "router.sim.b_k", d, d);
    b = b.raw("router.sim.energy_strength", &[1], 0, 0.25f32.to_le_bytes().to_vec());
    b = add_gn(b, "router.chunker.gn", 2);
    b = add_lin(b, &mut rng, "router.chunker.proj.weight", "router.chunker.proj.bias", 2, d);
    b = b.raw("router.chunker.logit_weight", &[4], 0, f32_bytes(&mut rng, 4, 0.5));
    b = b.raw("router.chunker.logit_bias", &[1], 0, 0.0f32.to_le_bytes().to_vec());

    b = b.raw("sep.concat.dw.weight", &[1, d], 0, f32_bytes(&mut rng, d, 0.2));
    b = b.raw("sep.concat.dw.bias", &[d], 0, f32_bytes(&mut rng, d, 0.05));
    b = b.raw("sep.concat.prelu", &[1], 0, 0.25f32.to_le_bytes().to_vec());

    for path in ["freq", "frame"] {
      let up = format!("sep.{path}.uconv");
      b = add_lin(b, &mut rng, &format!("{up}.in.weight"), &format!("{up}.in.bias"), d, h);
      b = add_gn(b, &format!("{up}.in.norm"), h);
      b = b.raw(&format!("{up}.in.prelu"), &[1], 0, 0.25f32.to_le_bytes().to_vec());
      for l in 0..depth {
        b = b.raw(&format!("{up}.spp.{l}.dw.weight"), &[5, h], 0, f32_bytes(&mut rng, 5 * h, 0.1));
        b = b.raw(&format!("{up}.spp.{l}.dw.bias"), &[h], 0, f32_bytes(&mut rng, h, 0.05));
        b = add_gn(b, &format!("{up}.spp.{l}.norm"), h);
        b = add_ims(b, &mut rng, &format!("{up}.fuse.{l}"), h);
      }
      for l in 0..depth - 1 {
        b = add_ims(b, &mut rng, &format!("{up}.last.{l}"), h);
      }
      b = add_lin(b, &mut rng, &format!("{up}.out.weight"), &format!("{up}.out.bias"), h, d);
      b = add_gn(b, &format!("{up}.out.norm"), d);

      let ap = format!("sep.{path}.attn");
      b = add_gn(b, &format!("{ap}.in_norm"), d);
      for hi in 0..n_head {
        let hp = format!("{ap}.h{hi}");
        b = add_lin(b, &mut rng, &format!("{hp}.q.weight"), &format!("{hp}.q.bias"), d, hid_chan);
        b = add_lin(b, &mut rng, &format!("{hp}.k.weight"), &format!("{hp}.k.bias"), d, hid_chan);
        b = add_lin(b, &mut rng, &format!("{hp}.v.weight"), &format!("{hp}.v.bias"), d, v_head);
      }
      b = add_lin(b, &mut rng, &format!("{ap}.out.weight"), &format!("{ap}.out.bias"), d, d);
      b = b.raw(&format!("{ap}.out.prelu"), &[1], 0, 0.25f32.to_le_bytes().to_vec());
      b = add_gn(b, &format!("sep.{path}.norm"), d);
    }

    b = b.raw("dechunk.ema_logit", &[d], 0, f32_bytes(&mut rng, d, 0.5));
    b = b.raw("dechunk.refine.dw.weight", &[3, d], 0, f32_bytes(&mut rng, 3 * d, 0.1));
    b = b.raw("dechunk.refine.dw.bias", &[d], 0, f32_bytes(&mut rng, d, 0.05));
    b = b.raw("dechunk.refine.prelu", &[1], 0, 0.25f32.to_le_bytes().to_vec());
    b = add_lin(b, &mut rng, "dechunk.refine.pw.weight", "dechunk.refine.pw.bias", d, d);
    b = add_gn(b, "dechunk.refine.norm", d);
    b = b.raw("dechunk.mask.prelu1", &[1], 0, 0.25f32.to_le_bytes().to_vec());
    b = add_lin(b, &mut rng, "dechunk.mask.conv1.weight", "dechunk.mask.conv1.bias", d, 2 * d);
    b = b.raw("dechunk.mask.prelu2", &[1], 0, 0.25f32.to_le_bytes().to_vec());
    let group_in = (2 * d) / 3;
    for s in 0..3 {
      b = add_lin(
        b,
        &mut rng,
        &format!("dechunk.mask.conv2.g{s}.weight"),
        &format!("dechunk.mask.conv2.g{s}.bias"),
        group_in,
        4,
      );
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

    // Multi-chunk OLA boundary stitching across hop=512, chunk=1024.
    let long_sig: Vec<f32> =
      (0..1800).map(|i| 0.3 * (i as f32 * 0.07).sin() + 0.25 * (i as f32 * 0.29).cos()).collect();
    let ola = model.separate(&long_sig);
    for stem in &ola {
      assert_eq!(stem.len(), long_sig.len());
      assert!(stem.iter().all(|&v| v.is_finite()));
    }
    let ola_err = long_sig
      .iter()
      .enumerate()
      .map(|(i, &x)| (ola[0][i] + ola[1][i] + ola[2][i] - x).abs())
      .fold(0.0f32, f32::max);
    assert!(ola_err < 1e-4, "OLA mixture consistency error {ola_err} too large");

    // Verify exact uniform rectangular averaging inside overlap [512, 1024).
    let w0 = model.separate_chunk(&long_sig[0..1024]);
    let w1 = model.separate_chunk(&long_sig[512..1536]);
    for i in 512..1024 {
      for s in 0..3 {
        let want = 0.5 * (w0[s][i] + w1[s][i - 512]);
        assert!(
          (ola[s][i] - want).abs() < 1e-6,
          "OLA mismatch at stem={s} sample={i}: got {}, want {want}",
          ola[s][i]
        );
      }
    }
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

    // Valid metadata but missing tensors.
    let missing_tensors = Builder::default()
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
      .strs("stt.dbs_tiger.stems", &["music", "sfx", "speech"])
      .build();
    assert!(load_from_bytes("missing-tensors", missing_tensors).is_err());

    // Valid metadata with wrong router.conv1.weight shape.
    let bad_shape = Builder::default()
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
      .strs("stt.dbs_tiger.stems", &["music", "sfx", "speech"])
      .raw("router.conv1.weight", &[5, 5, 2, 4], 0, vec![0; 5 * 5 * 2 * 4 * 4])
      .build();
    assert!(load_from_bytes("bad-shape", bad_shape).is_err());
  }
}
