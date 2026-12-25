// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use half::f16;

use super::super::engine::greedy;
use super::super::gelu_tanh;
use super::config::Config;
use crate::cpu::gemm::{Linear as CpuLinear, gemm as cpu_gemm, gemv as cpu_gemv, gemv_argmax};
use crate::cpu::ops::{head_norm as cpu_head_norm, rms_norm as cpu_rms_norm};
use crate::error::{Result, bail};
use crate::gguf::{Gguf, Tensor, Type};
use crate::gpu::Epilogue;
use crate::transformer::parallel;

struct AttendArgs<'a> {
  q: &'a [f32],
  k: &'a [f32],
  v: &'a [f32],
  pos: usize,
  window: usize,
}

struct RopeTables<'a> {
  swa: &'a [f32],
  full: &'a [f32],
}

/// A vocabulary-sized embedding read row by row from the file's raw bytes, so the packed table
/// (the PLE token embedding is `layers * ple_dim` wide) never expands to F32 as a whole.
pub(super) struct Rows {
  pub(super) data: Vec<u8>,
  pub(super) ty: Type,
  pub(super) row_bytes: usize,
  pub(super) row_len: usize,
}

impl Rows {
  pub(super) fn load(t: &Tensor) -> Result<Self> {
    let ty = t.ty;
    if !matches!(
      ty,
      Type::F32 | Type::F16 | Type::BF16 | Type::Q8_0 | Type::Q4_K | Type::Q5_K | Type::Q6_K
    ) {
      bail!("gemma4 per-layer token embedding: unsupported type {ty:?}");
    }
    let row_len = t.len() / t.dims.last().unwrap();
    let mut data = Vec::new();
    t.read(1 << 20, |_, piece| data.extend_from_slice(piece))?;
    let row_bytes = data.len() / t.dims.last().unwrap();
    Ok(Self { data, ty, row_bytes, row_len })
  }

  pub(super) fn row_into(&self, id: usize, out: &mut [f32]) {
    let out = &mut out[..self.row_len];
    let row = &self.data[id * self.row_bytes..][..self.row_bytes];
    match self.ty {
      Type::F32 => {
        for (o, c) in out.iter_mut().zip(row.as_chunks::<4>().0) {
          *o = f32::from_le_bytes(*c);
        }
      }
      Type::F16 => {
        for (o, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
          *o = f16::from_le_bytes(*c).to_f32();
        }
      }
      Type::BF16 => {
        for (o, c) in out.iter_mut().zip(row.as_chunks::<2>().0) {
          *o = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16);
        }
      }
      Type::Q8_0 => {
        for (o, b) in out.as_chunks_mut::<32>().0.iter_mut().zip(row.as_chunks::<34>().0) {
          let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
          for (o, &q) in o.iter_mut().zip(&b[2..]) {
            *o = q as i8 as f32 * d;
          }
        }
      }
      Type::Q4_K | Type::Q5_K => {
        let (size, five) = if self.ty == Type::Q4_K { (144, false) } else { (176, true) };
        for (o, b) in out.as_chunks_mut::<256>().0.iter_mut().zip(row.chunks_exact(size)) {
          let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
          let min = f16::from_le_bytes([b[2], b[3]]).to_f32();
          let scales: &[u8; 12] = b[4..16].try_into().unwrap();
          let codes = if five {
            crate::gguf::q5k_codes(b.try_into().unwrap())
          } else {
            crate::gguf::q4k_codes(b[16..].try_into().unwrap())
          };
          for j in 0..8 {
            let (sc, m) = crate::gguf::scale_min_k4(scales, j);
            let (d1, m1) = (d * sc as f32, min * m as f32);
            for l in 0..32 {
              o[j * 32 + l] = d1 * codes[j * 32 + l] as f32 - m1;
            }
          }
        }
      }
      Type::Q6_K => {
        for (o, b) in out.as_chunks_mut::<256>().0.iter_mut().zip(row.as_chunks::<210>().0) {
          let d = f16::from_le_bytes([b[208], b[209]]).to_f32();
          let scales: &[u8; 16] = b[192..208].try_into().unwrap();
          let codes = crate::gguf::q6k_codes(b);
          for i in 0..256 {
            o[i] = d * scales[i / 16] as i8 as f32 * codes[i] as f32;
          }
        }
      }
      _ => unreachable!(),
    }
  }
}

/// How a layer obtains its K/V cache: either it projects and writes its own entry at `slot` in
/// the dense `Vec<KvCache<_>>`, or it reads the shared `slot` written by an earlier layer.
pub(super) enum LayerKv<L, N> {
  Own { slot: usize, k: L, v: L, k_norm: N },
  Shared { slot: usize },
}

impl<L, N> LayerKv<L, N> {
  pub(super) fn slot(&self) -> usize {
    match self {
      Self::Own { slot, .. } | Self::Shared { slot } => *slot,
    }
  }
}

/// One owned layer's K/V cache buffers, stored densely in `0..cfg.own_kv_layers()`.
pub(super) struct KvCache<B> {
  pub(super) k: B,
  pub(super) v: B,
}

struct CpuLayer {
  pub(super) hd: usize,
  pub(super) sliding: bool,
  pub(super) attn_norm: Vec<f32>,
  pub(super) q: CpuLinear,
  pub(super) q_norm: Vec<f32>,
  pub(super) kv: LayerKv<CpuLinear, Vec<f32>>,
  pub(super) o: CpuLinear,
  pub(super) post_attn_norm: Vec<f32>,
  pub(super) ffn_norm: Vec<f32>,
  pub(super) gate: CpuLinear,
  pub(super) up: CpuLinear,
  pub(super) down: CpuLinear,
  pub(super) post_ffw_norm: Vec<f32>,
  pub(super) inp_gate: CpuLinear,
  pub(super) proj: CpuLinear,
  pub(super) post_norm: Vec<f32>,
  pub(super) out_scale: f32,
}

struct CpuState {
  /// Per own K/V layer (`0..cfg.own_kv_layers()`): `[cols][kv_heads * hd]` f32.
  pub(super) kv: Vec<KvCache<Vec<f32>>>,
}

pub(crate) struct CpuModel {
  cfg: Config,
  layers: Vec<CpuLayer>,
  norm: Vec<f32>,
  embed: CpuLinear,
  ple_model_proj: CpuLinear,
  ple_proj_norm: Vec<f32>,
  ple_tok: Rows,
  rope_freqs: Vec<f32>,
}

impl CpuModel {
  pub fn load(g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, heads, kv_heads) = (cfg.d, cfg.heads, cfg.kv_heads);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&format!("blk.{i}.{n}"), dims);
      let hd = cfg.hd(i);
      let ffn = cfg.ffn[i];
      let q_dim = heads * hd;
      let kv_dim = kv_heads * hd;
      let kv = if cfg.is_shared(i) {
        LayerKv::Shared { slot: cfg.kv_source(i) }
      } else {
        LayerKv::Own {
          slot: i,
          k: CpuLinear::new(&[w("attn_k.weight", &[d, kv_dim])?], Vec::new())?,
          v: CpuLinear::new(&[w("attn_v.weight", &[d, kv_dim])?], Vec::new())?,
          k_norm: w("attn_k_norm.weight", &[hd])?.to_f32()?,
        }
      };
      Ok(CpuLayer {
        hd,
        sliding: cfg.sliding[i],
        attn_norm: w("attn_norm.weight", &[d])?.to_f32()?,
        q: CpuLinear::new(&[w("attn_q.weight", &[d, q_dim])?], Vec::new())?,
        q_norm: w("attn_q_norm.weight", &[hd])?.to_f32()?,
        kv,
        o: CpuLinear::new(&[w("attn_output.weight", &[q_dim, d])?], Vec::new())?,
        post_attn_norm: w("post_attention_norm.weight", &[d])?.to_f32()?,
        ffn_norm: w("ffn_norm.weight", &[d])?.to_f32()?,
        gate: CpuLinear::new(&[w("ffn_gate.weight", &[d, ffn])?], Vec::new())?,
        up: CpuLinear::new(&[w("ffn_up.weight", &[d, ffn])?], Vec::new())?,
        down: CpuLinear::new(&[w("ffn_down.weight", &[ffn, d])?], Vec::new())?,
        post_ffw_norm: w("post_ffw_norm.weight", &[d])?.to_f32()?,
        inp_gate: CpuLinear::new(&[w("inp_gate.weight", &[d, cfg.ple_dim])?], Vec::new())?,
        proj: CpuLinear::new(&[w("proj.weight", &[cfg.ple_dim, d])?], Vec::new())?,
        post_norm: w("post_norm.weight", &[d])?.to_f32()?,
        out_scale: w("layer_output_scale.weight", &[1])?.to_f32()?[0],
      })
    };
    let total_ple = cfg.layers * cfg.ple_dim;
    let (layers, embed, ple_model_proj, ple_tok) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = CpuLinear::new(&[g.tensor("token_embd.weight", &[d, cfg.vocab])?], Vec::new());
      let proj =
        CpuLinear::new(&[g.tensor("per_layer_model_proj.weight", &[d, total_ple])?], Vec::new());
      let tok = Rows::load(&g.tensor("per_layer_token_embd.weight", &[total_ple, cfg.vocab])?);
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?, proj?, tok?))
    })?;
    let norm = g.tensor("output_norm.weight", &[d])?.to_f32()?;
    // Scaling `per_layer_model_proj` by 1/√d before RMSNorm cancels out of the numerator and
    // denominator, leaving only `eps * d` inside the square root; `ple_proj_norm` stays unscaled.
    let ple_proj_norm = g.tensor("per_layer_proj_norm.weight", &[cfg.ple_dim])?.to_f32()?;
    let rope_freqs = g.tensor("rope_freqs.weight", &[cfg.hd_full / 2])?.to_f32()?;
    Ok(Self { cfg, layers, norm, embed, ple_model_proj, ple_proj_norm, ple_tok, rope_freqs })
  }

  fn new_state(&self, cols: usize) -> CpuState {
    let c = &self.cfg;
    let kv = (0..c.own_kv_layers())
      .map(|i| {
        let n = cols * c.kv_heads * c.hd(i);
        KvCache { k: vec![0.0; n], v: vec![0.0; n] }
      })
      .collect();
    CpuState { kv }
  }

  fn tables(&self, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let c = &self.cfg;
    (
      c.rope_table(c.rope_theta_swa, c.hd_swa, cols, None),
      c.rope_table(c.rope_theta_full, c.hd_full, cols, Some(self.rope_freqs.as_slice())),
    )
  }

  /// The PLE rows of `ids`, `[rows][layers * ple_dim]`, from the (scaled) embeddings `x`.
  fn ple_rows(&self, x: &[f32], ids: &[u32], rows: usize) -> Vec<f32> {
    let c = &self.cfg;
    let (ple, total) = (c.ple_dim, c.layers * c.ple_dim);
    let mut ctx = vec![0.0; rows * total];
    if rows == 1 {
      cpu_gemv(x, &self.ple_model_proj, &mut ctx, Epilogue::Bias);
    } else {
      cpu_gemm(x, &self.ple_model_proj, &mut ctx, rows, Epilogue::Bias);
    }
    let mut normed = vec![0.0; ple];
    let eps = c.rms_eps * c.d as f32;
    for row in ctx.chunks_exact_mut(ple) {
      cpu_rms_norm(row, &self.ple_proj_norm, &mut normed, eps);
      row.copy_from_slice(&normed);
    }
    let mut tok = vec![0.0; total];
    let tok_scale = (ple as f32).sqrt();
    let mix = std::f32::consts::FRAC_1_SQRT_2;
    for (r, &id) in ids.iter().enumerate() {
      self.ple_tok.row_into(id as usize, &mut tok);
      for (i, &t) in tok.iter().enumerate().take(total) {
        let at = r * total + i;
        ctx[at] = (ctx[at] + t * tok_scale) * mix;
      }
    }
    ctx
  }

  fn attend_row(&self, args: AttendArgs<'_>, o: &mut [f32], scores: &mut Vec<f32>) {
    let AttendArgs { q, k, v, pos, window } = args;
    let c = &self.cfg;
    let (heads, kv_heads, hd, group) = (c.heads, c.kv_heads, q.len() / c.heads, c.group());
    let start = if window == 0 { 0 } else { (pos + 1).saturating_sub(window) };
    let count = pos + 1 - start;
    if scores.len() < count {
      scores.resize(count, 0.0);
    }
    let scores = &mut scores[..count];
    for h in 0..heads {
      let kh = h / group;
      let qh = &q[h * hd..][..hd];
      for (t, s) in scores.iter_mut().enumerate() {
        let kb = ((start + t) * kv_heads + kh) * hd;
        *s = qh.iter().zip(&k[kb..][..hd]).map(|(a, b)| a * b).sum();
      }
      let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
      let mut sum = 0.0;
      for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
      }
      let inv = 1.0 / sum;
      let oh = &mut o[h * hd..][..hd];
      oh.fill(0.0);
      for (t, &w) in scores.iter().enumerate() {
        let vb = ((start + t) * kv_heads + kh) * hd;
        let w = w * inv;
        for i in 0..hd {
          oh[i] += w * v[vb + i];
        }
      }
    }
  }

  fn forward_rows(
    &self,
    state: &mut CpuState,
    ids: &[u32],
    pos: usize,
    rope: RopeTables<'_>,
    need_argmax: bool,
  ) -> u32 {
    let RopeTables { swa: rope_swa, full: rope_full } = rope;
    let c = &self.cfg;
    let rows = ids.len();
    let d = c.d;
    let total_ple = c.layers * c.ple_dim;
    let sqrt_d = (d as f32).sqrt();

    let mut x = vec![0.0; rows * d];
    for (&id, dst) in ids.iter().zip(x.chunks_exact_mut(d)) {
      self.embed.row_into(id as usize, dst);
      for v in dst.iter_mut() {
        *v *= sqrt_d;
      }
    }
    let ple = self.ple_rows(&x, ids, rows);

    let max_hd = c.hd_full.max(c.hd_swa);
    let q_max = c.heads * max_hd;
    let kv_max = c.kv_heads * max_hd;
    let mut y = vec![0.0; rows * d];
    let mut q = vec![0.0; rows * q_max];
    let mut k = vec![0.0; rows * kv_max];
    let mut v = vec![0.0; rows * kv_max];
    let mut att = vec![0.0; rows * q_max];
    let mut h = vec![0.0; rows * c.d_ff];
    let mut f = vec![0.0; rows * c.d_ff];
    let mut p = vec![0.0; rows * c.ple_dim];
    let mut o = vec![0.0; rows * d];
    let ones = vec![1.0; max_hd];
    let mut scores = Vec::new();

    let mm = |a: &[f32], l: &CpuLinear, out: &mut [f32]| {
      if rows == 1 {
        cpu_gemv(a, l, out, Epilogue::Bias);
      } else {
        cpu_gemm(a, l, out, rows, Epilogue::Bias);
      }
    };

    for (li, layer) in self.layers.iter().enumerate() {
      let hd = layer.hd;
      let q_dim = c.heads * hd;
      let kv_dim = c.kv_heads * hd;
      let rope = if layer.sliding { rope_swa } else { rope_full };

      cpu_rms_norm(&x, &layer.attn_norm, &mut y, c.rms_eps);
      mm(&y, &layer.q, &mut q[..rows * q_dim]);
      cpu_head_norm(
        &mut q[..rows * q_dim],
        [q_dim, 0, c.heads],
        &layer.q_norm,
        c.rms_eps,
        Some(&rope[pos * hd..]),
      );
      let slot = match &layer.kv {
        LayerKv::Own { slot, k: kl, v: vl, k_norm } => {
          mm(&y, kl, &mut k[..rows * kv_dim]);
          mm(&y, vl, &mut v[..rows * kv_dim]);
          cpu_head_norm(
            &mut k[..rows * kv_dim],
            [kv_dim, 0, c.kv_heads],
            k_norm,
            c.rms_eps,
            Some(&rope[pos * hd..]),
          );
          cpu_head_norm(
            &mut v[..rows * kv_dim],
            [kv_dim, 0, c.kv_heads],
            &ones[..hd],
            c.rms_eps,
            None,
          );
          let cache = &mut state.kv[*slot];
          for r in 0..rows {
            let at = (pos + r) * kv_dim;
            cache.k[at..][..kv_dim].copy_from_slice(&k[r * kv_dim..][..kv_dim]);
            cache.v[at..][..kv_dim].copy_from_slice(&v[r * kv_dim..][..kv_dim]);
          }
          *slot
        }
        LayerKv::Shared { slot } => *slot,
      };
      let cache = &state.kv[slot];
      let window = if layer.sliding { c.sliding_window } else { 0 };
      for r in 0..rows {
        let base = r * q_dim;
        let (q_row, o_row) = (&q[base..][..q_dim], &mut att[base..][..q_dim]);
        self.attend_row(
          AttendArgs { q: q_row, k: &cache.k, v: &cache.v, pos: pos + r, window },
          o_row,
          &mut scores,
        );
      }
      mm(&att[..rows * q_dim], &layer.o, &mut o);
      cpu_rms_norm(&o, &layer.post_attn_norm, &mut y, c.rms_eps);
      for i in 0..rows * d {
        x[i] += y[i];
      }

      let ffn = c.ffn[li];
      cpu_rms_norm(&x, &layer.ffn_norm, &mut y, c.rms_eps);
      mm(&y, &layer.gate, &mut h[..rows * ffn]);
      mm(&y, &layer.up, &mut f[..rows * ffn]);
      for (g, u) in h[..rows * ffn].iter_mut().zip(&f[..rows * ffn]) {
        *g = gelu_tanh(*g) * u;
      }
      mm(&h[..rows * ffn], &layer.down, &mut o);
      cpu_rms_norm(&o, &layer.post_ffw_norm, &mut y, c.rms_eps);
      for i in 0..rows * d {
        x[i] += y[i];
      }

      mm(&x, &layer.inp_gate, &mut p);
      for r in 0..rows {
        let off = r * total_ple + li * c.ple_dim;
        for i in 0..c.ple_dim {
          p[r * c.ple_dim + i] = gelu_tanh(p[r * c.ple_dim + i]) * ple[off + i];
        }
      }
      mm(&p, &layer.proj, &mut o);
      cpu_rms_norm(&o, &layer.post_norm, &mut y, c.rms_eps);
      for i in 0..rows * d {
        x[i] = (x[i] + y[i]) * layer.out_scale;
      }
    }

    if !need_argmax {
      return 0;
    }
    let last = &x[(rows - 1) * d..];
    cpu_rms_norm(last, &self.norm, &mut y[..d], c.rms_eps);
    gemv_argmax(&y[..d], &self.embed)
  }

  pub fn generate(&self, prompt: &[u32], max_new: usize) -> Vec<u32> {
    let cols = prompt.len() + max_new;
    let (rope_swa, rope_full) = self.tables(cols);
    let mut state = self.new_state(cols);
    let prefill = prompt.len();
    let first = self.forward_rows(
      &mut state,
      prompt,
      0,
      RopeTables { swa: &rope_swa, full: &rope_full },
      true,
    );
    greedy(
      first,
      prefill,
      max_new,
      |id| self.cfg.is_stop(id),
      |tok, pos| {
        self.forward_rows(
          &mut state,
          &[tok],
          pos,
          RopeTables { swa: &rope_swa, full: &rope_full },
          true,
        )
      },
    )
  }
}
