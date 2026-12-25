// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use half::f16;

use super::super::engine::greedy;
use super::config::Config;
use crate::cpu::gemm::{Linear as CpuLinear, Out, gemm as cpu_gemm, gemv as cpu_gemv, gemv_argmax};
use crate::cpu::ops::{rms_norm as cpu_rms_norm, softmax_row, swiglu as cpu_swiglu};
use crate::cpu::{f16_to_f32, f32_to_f16, par_range};
use crate::error::Result;
use crate::gguf::Gguf;
use crate::gpu::Epilogue;
use crate::transformer::parallel;

#[inline(always)]
fn silu(x: f32) -> f32 {
  x / (1.0 + (-x).exp())
}

#[inline(always)]
pub(super) fn sigmoid(x: f32) -> f32 {
  1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
  if x > 0.0 { x + (-x).exp().ln_1p() } else { x.exp().ln_1p() }
}

// ============================================================================
// Pure-Rust CPU primitives (shared with unit tests for GPU parity checks)
// ============================================================================

/// Causal depthwise conv1d + SiLU over `rows` rows of `input` (`[rows][in_stride]`), updating
/// `state` (`[conv_dim][conv_k - 1]`) and writing `out` (`[rows][conv_dim]`).
pub(crate) fn cpu_conv_silu(
  input: &[f32],
  weight: &[f32],
  state: &mut [f32],
  out: &mut [f32],
  rows: usize,
  [conv_dim, conv_k, in_stride]: [usize; 3],
) {
  let st_len = conv_k - 1;
  for c in 0..conv_dim {
    let w = &weight[c * conv_k..][..conv_k];
    let st = &mut state[c * st_len..][..st_len];
    for r in 0..rows {
      let x = input[r * in_stride + c];
      let mut y = x * w[st_len];
      for i in 0..st_len {
        y += st[i] * w[i];
      }
      out[r * conv_dim + c] = silu(y);
      if st_len > 0 {
        st.copy_within(1..st_len, 0);
        st[st_len - 1] = x;
      }
    }
  }
}

/// L2-normalizes Q and K heads in `qkv` (`x / sqrt(sum(x^2) + eps)`) and computes `g` and `beta`
/// in place in `ba`.
pub(crate) fn cpu_gdn_prep(
  qkv: &mut [f32],
  ba: &mut [f32],
  dt_bias: &[f32],
  ssm_a: &[f32],
  rows: usize,
  [conv_dim, num_k_heads, head_k_dim, num_v_heads, ba_stride]: [usize; 5],
  eps: f32,
) {
  for r in 0..rows {
    let row = &mut qkv[r * conv_dim..][..conv_dim];
    for h in 0..2 * num_k_heads {
      let head = &mut row[h * head_k_dim..][..head_k_dim];
      let sum_sq: f32 = head.iter().map(|&v| v * v).sum();
      let inv = 1.0 / (sum_sq + eps).sqrt();
      for v in head {
        *v *= inv;
      }
    }
    let b_row = &mut ba[r * ba_stride..][..2 * num_v_heads];
    for h in 0..num_v_heads {
      let alpha = b_row[h];
      let beta_raw = b_row[num_v_heads + h];
      b_row[h] = ssm_a[h] * softplus(alpha + dt_bias[h]);
      b_row[num_v_heads + h] = sigmoid(beta_raw);
    }
  }
}

/// Gated DeltaNet recurrence over `rows` tokens on CPU. `state` layout is `[H_v][S_v][S_k]`
/// (transposed: `state[h][j][i] = S[h][i][j]`).
pub(crate) fn cpu_gdn_recur(
  qkv: &[f32],
  ba: &[f32],
  state: &mut [f32],
  out: &mut [f32],
  rows: usize,
  [conv_dim, num_k_heads, hd, num_v_heads, ba_stride]: [usize; 5],
) {
  let key_dim = num_k_heads * hd;
  let val_dim = num_v_heads * hd;
  let scale = 1.0 / (hd as f32).sqrt();
  let state_ptr = Out(state.as_mut_ptr());
  let out_ptr = Out(out.as_mut_ptr());
  par_range(
    num_v_heads,
    || (),
    |_, hv| {
      let hk = hv % num_k_heads;
      // SAFETY: each `hv` owns disjoint `[hv * hd * hd .. (hv + 1) * hd * hd]` state slice.
      let m = unsafe { state_ptr.slice_mut(hv * hd * hd, hd * hd) };
      for r in 0..rows {
        let q = &qkv[r * conv_dim + hk * hd..][..hd];
        let k = &qkv[r * conv_dim + key_dim + hk * hd..][..hd];
        let v = &qkv[r * conv_dim + 2 * key_dim + hv * hd..][..hd];
        let dec = ba[r * ba_stride + hv].exp();
        let beta = ba[r * ba_stride + num_v_heads + hv];
        // SAFETY: each `hv` owns disjoint `[r * val_dim + hv * hd .. + hd]` output slice.
        let o = unsafe { out_ptr.slice_mut(r * val_dim + hv * hd, hd) };
        for j in 0..hd {
          let row_m = &mut m[j * hd..][..hd];
          let mut pred = 0.0f32;
          for i in 0..hd {
            let mv = row_m[i] * dec;
            row_m[i] = mv;
            pred += mv * k[i];
          }
          let delta = (v[j] - pred) * beta;
          let mut acc = 0.0f32;
          for i in 0..hd {
            let mv = row_m[i] + delta * k[i];
            row_m[i] = mv;
            acc += mv * q[i];
          }
          o[j] = acc * scale;
        }
      }
    },
  );
}

/// Per-head gated RMSNorm in place on `x` (`[rows][H_v * hd]`) using `z` at offset `conv_dim`
/// inside `qkvz` (`[rows][qkvz_stride]`).
pub(crate) fn cpu_norm_gated(
  x: &mut [f32],
  qkvz: &[f32],
  weight: &[f32],
  rows: usize,
  [num_v_heads, hd, qkvz_stride, conv_dim]: [usize; 4],
  eps: f32,
) {
  let val_dim = num_v_heads * hd;
  for r in 0..rows {
    for h in 0..num_v_heads {
      let xh = &mut x[r * val_dim + h * hd..][..hd];
      let zh = &qkvz[r * qkvz_stride + conv_dim + h * hd..][..hd];
      let sum_sq: f32 = xh.iter().map(|&v| v * v).sum();
      let inv = 1.0 / (sum_sq / hd as f32 + eps).sqrt();
      for i in 0..hd {
        xh[i] = xh[i] * inv * weight[i] * silu(zh[i]);
      }
    }
  }
}

/// Per-head RMSNorm + partial NeoX RoPE on the first `rope_dim` elements of a single head vector.
pub(crate) fn cpu_head_norm_partial_rope(
  head: &mut [f32],
  weight: &[f32],
  rope_row: &[f32],
  rope_dim: usize,
  eps: f32,
) {
  let hd = head.len();
  let half_rot = rope_dim / 2;
  let sum_sq: f32 = head.iter().map(|&v| v * v).sum();
  let inv = 1.0 / (sum_sq / hd as f32 + eps).sqrt();
  for i in 0..half_rot {
    let x0 = head[i] * inv * weight[i];
    let x1 = head[half_rot + i] * inv * weight[half_rot + i];
    let cs = rope_row[i];
    let sn = rope_row[half_rot + i];
    head[i] = x0 * cs - x1 * sn;
    head[half_rot + i] = x1 * cs + x0 * sn;
  }
  for i in rope_dim..hd {
    head[i] = head[i] * inv * weight[i];
  }
}

// ============================================================================
// CPU Model & Runtime
// ============================================================================

enum CpuLayerKind {
  Recurrent {
    state_idx: usize,
    qkvz: CpuLinear,
    ba: CpuLinear,
    conv_w: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_norm: Vec<f32>,
    ssm_out: CpuLinear,
  },
  FullAttn {
    state_idx: usize,
    qkv: CpuLinear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: CpuLinear,
  },
}

struct CpuLayer {
  norm_attn: Vec<f32>,
  kind: CpuLayerKind,
  norm_ffn: Vec<f32>,
  up: CpuLinear,
  down: CpuLinear,
}

pub(crate) struct CpuModel {
  pub cfg: Config,
  layers: Vec<CpuLayer>,
  norm: Vec<f32>,
  embed: CpuLinear,
  lm_head: Option<CpuLinear>,
}

type KvPair = (Vec<Vec<f16>>, Vec<Vec<f16>>);

pub(crate) struct CpuState {
  /// Dense recurrent-layer state: `[conv_dim][conv_k - 1]` and `[H_v][S_v][S_k]`.
  recr: Vec<(Vec<f32>, Vec<f32>)>,
  /// Dense full-attention KV cache: `k[kv_heads][cols * hd]`, `v[kv_heads][cols * hd]`.
  kv: Vec<KvPair>,
  cols: usize,
  hd: usize,
}

impl CpuState {
  fn ensure(&mut self, need: usize) {
    if need <= self.cols {
      return;
    }
    let new_cols = need.max(self.cols.saturating_mul(2)).next_multiple_of(256);
    let len = new_cols * self.hd;
    for slot in &mut self.kv {
      for b in slot.0.iter_mut().chain(&mut slot.1) {
        b.resize(len, f16::ZERO);
      }
    }
    self.cols = new_cols;
  }
}

impl CpuModel {
  pub fn load(g: &Gguf, cfg: Config) -> Result<Self> {
    let (d, f) = (cfg.d, cfg.d_ff);
    let layer = |i: usize| {
      let w = |n: &str, dims: &[usize]| g.tensor(&format!("blk.{i}.{n}"), dims);
      let norm_attn = w("attn_norm.weight", &[d])?.to_f32()?;
      let is_r = cfg.recurrent[i];
      let state_idx = cfg.recurrent[..i].iter().filter(|&&r| r == is_r).count();
      let kind = if is_r {
        let qkvz = CpuLinear::new(
          &[
            w("attn_qkv.weight", &[d, cfg.conv_dim()])?,
            w("attn_gate.weight", &[d, cfg.val_dim()])?,
          ],
          Vec::new(),
        )?;
        let ba = CpuLinear::new(
          &[
            w("ssm_alpha.weight", &[d, cfg.num_v_heads])?,
            w("ssm_beta.weight", &[d, cfg.num_v_heads])?,
          ],
          Vec::new(),
        )?;
        CpuLayerKind::Recurrent {
          state_idx,
          qkvz,
          ba,
          conv_w: w("ssm_conv1d.weight", &[cfg.conv_k, cfg.conv_dim()])?.to_f32()?,
          dt_bias: w("ssm_dt.bias", &[cfg.num_v_heads])?.to_f32()?,
          ssm_a: w("ssm_a", &[cfg.num_v_heads])?.to_f32()?,
          ssm_norm: w("ssm_norm.weight", &[cfg.head_k_dim])?.to_f32()?,
          ssm_out: CpuLinear::new(&[w("ssm_out.weight", &[cfg.val_dim(), d])?], Vec::new())?,
        }
      } else {
        let qkv = CpuLinear::new(
          &[
            w("attn_q.weight", &[d, cfg.attn_q_total()])?,
            w("attn_k.weight", &[d, cfg.attn_kv_dim()])?,
            w("attn_v.weight", &[d, cfg.attn_kv_dim()])?,
          ],
          Vec::new(),
        )?;
        CpuLayerKind::FullAttn {
          state_idx,
          qkv,
          q_norm: w("attn_q_norm.weight", &[cfg.hd])?.to_f32()?,
          k_norm: w("attn_k_norm.weight", &[cfg.hd])?.to_f32()?,
          out: CpuLinear::new(&[w("attn_output.weight", &[cfg.attn_q_dim(), d])?], Vec::new())?,
        }
      };
      let norm_ffn = w("post_attention_norm.weight", &[d])?.to_f32()?;
      let up = CpuLinear::new(
        &[w("ffn_up.weight", &[d, f])?, w("ffn_gate.weight", &[d, f])?],
        Vec::new(),
      )?;
      let down = CpuLinear::new(&[w("ffn_down.weight", &[f, d])?], Vec::new())?;
      Ok(CpuLayer { norm_attn, kind, norm_ffn, up, down })
    };
    let (layers, embed, lm_head) = std::thread::scope(|s| {
      let layers = s.spawn(|| parallel(cfg.layers, layer));
      let embed = CpuLinear::new(&[g.tensor("token_embd.weight", &[d, cfg.vocab_size])?], vec![]);
      let lm_head = if g.dims("output.weight").is_ok() {
        Some(CpuLinear::new(&[g.tensor("output.weight", &[d, cfg.vocab_size])?], vec![]))
      } else {
        None
      };
      let lm_head = lm_head.transpose()?;
      Ok::<_, crate::Error>((layers.join().unwrap()?, embed?, lm_head))
    })?;
    let norm = g.tensor("output_norm.weight", &[d])?.to_f32()?;
    Ok(Self { cfg, layers, norm, embed, lm_head })
  }

  fn new_state(&self, cols: usize) -> CpuState {
    let c = &self.cfg;
    let n_recr = c.recurrent.iter().filter(|&&r| r).count();
    let n_kv = c.layers - n_recr;
    let recr = (0..n_recr)
      .map(|_| {
        (
          vec![0.0f32; c.conv_dim() * (c.conv_k - 1)],
          vec![0.0f32; c.num_v_heads * c.head_k_dim * c.head_k_dim],
        )
      })
      .collect();
    let kv = (0..n_kv)
      .map(|_| {
        let k = (0..c.kv_heads).map(|_| vec![f16::ZERO; cols * c.hd]).collect();
        let v = (0..c.kv_heads).map(|_| vec![f16::ZERO; cols * c.hd]).collect();
        (k, v)
      })
      .collect();
    CpuState { recr, kv, cols, hd: c.hd }
  }

  fn forward_rows(
    &self,
    state: &mut CpuState,
    ids: &[u32],
    pos: usize,
    rope: &[f32],
    need_argmax: bool,
  ) -> u32 {
    let c = &self.cfg;
    let rows = ids.len();
    let (d, f) = (c.d, c.d_ff);
    state.ensure(pos + rows);

    let mut x = vec![0.0f32; rows * d];
    for (&id, dst) in ids.iter().zip(x.chunks_exact_mut(d)) {
      self.embed.row_into(id as usize, dst);
    }
    let mut y = vec![0.0f32; rows * d];
    let qkv_cap = c.qkvz_dim().max(c.attn_qkv_stride());
    let mut qkv = vec![0.0f32; rows * qkv_cap];
    let mut qkv_conv = vec![0.0f32; rows * c.conv_dim()];
    let mut ba = vec![0.0f32; rows * 2 * c.num_v_heads];
    let att_cap = c.val_dim().max(c.attn_q_dim());
    let mut att = vec![0.0f32; rows * att_cap];
    let mut h = vec![0.0f32; rows * 2 * f];
    let mut g = vec![0.0f32; rows * f];

    let mm = |a: &[f32], l: &CpuLinear, out: &mut [f32], e: Epilogue| match rows {
      1 => cpu_gemv(a, l, out, e),
      _ => cpu_gemm(a, l, out, rows, e),
    };

    for layer in &self.layers {
      cpu_rms_norm(&x, &layer.norm_attn, &mut y, c.rms_eps);
      match &layer.kind {
        CpuLayerKind::Recurrent {
          state_idx,
          qkvz,
          ba: ba_lin,
          conv_w,
          dt_bias,
          ssm_a,
          ssm_norm,
          ssm_out,
        } => {
          let qkvz_len = rows * c.qkvz_dim();
          mm(&y, qkvz, &mut qkv[..qkvz_len], Epilogue::Bias);
          let ba_len = rows * 2 * c.num_v_heads;
          mm(&y, ba_lin, &mut ba[..ba_len], Epilogue::Bias);
          let (conv_st, ssm_st) = &mut state.recr[*state_idx];
          cpu_conv_silu(
            &qkv[..qkvz_len],
            conv_w,
            conv_st,
            &mut qkv_conv,
            rows,
            [c.conv_dim(), c.conv_k, c.qkvz_dim()],
          );
          cpu_gdn_prep(
            &mut qkv_conv,
            &mut ba[..ba_len],
            dt_bias,
            ssm_a,
            rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, 2 * c.num_v_heads],
            c.rms_eps,
          );
          let out_len = rows * c.val_dim();
          cpu_gdn_recur(
            &qkv_conv,
            &ba[..ba_len],
            ssm_st,
            &mut att[..out_len],
            rows,
            [c.conv_dim(), c.num_k_heads, c.head_k_dim, c.num_v_heads, 2 * c.num_v_heads],
          );
          cpu_norm_gated(
            &mut att[..out_len],
            &qkv[..qkvz_len],
            ssm_norm,
            rows,
            [c.num_v_heads, c.head_k_dim, c.qkvz_dim(), c.conv_dim()],
            c.rms_eps,
          );
          mm(&att[..out_len], ssm_out, &mut x, Epilogue::Residual(1.0));
        }
        CpuLayerKind::FullAttn { state_idx, qkv: qkv_lin, q_norm, k_norm, out } => {
          let stride = c.attn_qkv_stride();
          let q_total = c.attn_q_total();
          let kv_dim = c.attn_kv_dim();
          let qkv_len = rows * stride;
          mm(&y, qkv_lin, &mut qkv[..qkv_len], Epilogue::Bias);
          let (k_cache, v_cache) = &mut state.kv[*state_idx];
          for r in 0..rows {
            let row = &mut qkv[r * stride..][..stride];
            let rope_row = &rope[(pos + r) * c.rope_dim..][..c.rope_dim];
            for hh in 0..c.heads {
              cpu_head_norm_partial_rope(
                &mut row[hh * 2 * c.hd..][..c.hd],
                q_norm,
                rope_row,
                c.rope_dim,
                c.rms_eps,
              );
            }
            for kh in 0..c.kv_heads {
              let k_head = &mut row[q_total + kh * c.hd..][..c.hd];
              cpu_head_norm_partial_rope(k_head, k_norm, rope_row, c.rope_dim, c.rms_eps);
              let dst_off = (pos + r) * c.hd;
              f32_to_f16(k_head, &mut k_cache[kh][dst_off..][..c.hd]);
              f32_to_f16(
                &row[q_total + kv_dim + kh * c.hd..][..c.hd],
                &mut v_cache[kh][dst_off..][..c.hd],
              );
            }
          }
          let group = c.heads / c.kv_heads;
          let scale = 1.0 / (c.hd as f32).sqrt();
          let att_len = rows * c.attn_q_dim();
          let att_ptr = Out(att.as_mut_ptr());
          let qkv_ref = &qkv[..qkv_len];
          par_range(
            rows * c.heads,
            || (vec![0.0f32; pos + rows], vec![0.0f32; c.hd]),
            |(scores, tmp), job| {
              let r = job / c.heads;
              let hh = job % c.heads;
              let kh = hh / group;
              let keys = pos + r + 1;
              let q_off = r * stride + hh * 2 * c.hd;
              let q_h = &qkv_ref[q_off..][..c.hd];
              let g_h = &qkv_ref[q_off + c.hd..][..c.hd];
              let k_buf = &k_cache[kh][..keys * c.hd];
              let v_buf = &v_cache[kh][..keys * c.hd];
              for t in 0..keys {
                f16_to_f32(&k_buf[t * c.hd..][..c.hd], tmp);
                let mut dot = 0.0f32;
                for i in 0..c.hd {
                  dot += q_h[i] * tmp[i];
                }
                scores[t] = dot;
              }
              softmax_row(&mut scores[..keys], scale);
              // SAFETY: each `(r, hh)` owns disjoint `[r * q_dim + hh * hd .. + hd]`.
              let o = unsafe { att_ptr.slice_mut(r * c.attn_q_dim() + hh * c.hd, c.hd) };
              o.fill(0.0);
              for t in 0..keys {
                let s = scores[t];
                f16_to_f32(&v_buf[t * c.hd..][..c.hd], tmp);
                for i in 0..c.hd {
                  o[i] += s * tmp[i];
                }
              }
              for i in 0..c.hd {
                o[i] *= sigmoid(g_h[i]);
              }
            },
          );
          mm(&att[..att_len], out, &mut x, Epilogue::Residual(1.0));
        }
      }
      cpu_rms_norm(&x, &layer.norm_ffn, &mut y, c.rms_eps);
      mm(&y, &layer.up, &mut h, Epilogue::Bias);
      cpu_swiglu(&h, &mut g, f);
      mm(&g, &layer.down, &mut x, Epilogue::Residual(1.0));
    }

    if !need_argmax {
      return 0;
    }
    let last = &x[(rows - 1) * d..];
    cpu_rms_norm(last, &self.norm, &mut y[..d], c.rms_eps);
    let head = self.lm_head.as_ref().unwrap_or(&self.embed);
    gemv_argmax(&y[..d], head)
  }

  pub fn generate(&self, prompt: &[u32], max_new: usize, rope: &[f32]) -> Vec<u32> {
    let mut state = self.new_state(prompt.len() + max_new);
    let prefill = prompt.len();
    let first = self.forward_rows(&mut state, prompt, 0, rope, true);
    greedy(
      first,
      prefill,
      max_new,
      |id| self.cfg.is_stop(id),
      |tok, pos| self.forward_rows(&mut state, &[tok], pos, rope, true),
    )
  }
}

// ============================================================================
