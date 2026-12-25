// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Weight-shared recurrent TIGER separator for DBS-TIGER-DnR (`JusperLee/DBS-TIGER-DnR`):
//! - For `iter == 0`: `h = mixture`.
//! - For `iter >= 1`: `h = concat_block(mixture + x)` (depthwise `Conv2d(D, D, 1, groups=D)` +
//!   `PReLU(1)`).
//! - Each iteration runs weight-shared `freq_path` then `frame_path`: `x =
//!   LayerNorm4D(Mhsa2d(UConvBlock(x))) + x`.
//! - `UConvBlock` (`D=132, H=256, depth=5`): `proj_1x1` -> `spp_dw` pyramid -> `global_f` via
//!   `adaptive_avg_pool1d` sum + `globalatt` MLP -> `loc_glo_fus` (k=1, no bias) -> `last_layer`
//!   (k=5, no bias, preserving the upstream `fused[i - 1]` quirk at `i == depth - 2`) -> `res_conv`
//!   + residual.
//! - `Mhsa2d`: `ATTConvActNorm` (`Conv1x1 -> PReLU -> LayerNorm4D(eps=1e-5)`) on fused Q/K/V and
//!   `attn_concat_proj`, plus residual.

use crate::cpu::gemm::{Linear, NR, panels, product, product_bias};
use crate::cpu::{ops, par_each};
use crate::error::{Result, bail};
use crate::gguf::{Tensor, Type};
use crate::gpu::Epilogue;

/// Dispatches a safe SIMD-friendly function to runtime-detected AVX-512F+FMA, AVX2+FMA, or
/// portable fallback (matching `src/cpu/ops.rs`).
macro_rules! dispatch_simd {
  ($scalar:ident, $avx2:ident, $avx512:ident, $($arg:expr),* $(,)?) => {{
    #[cfg(target_arch = "x86_64")]
    {
      if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX-512F and FMA support verified at runtime above.
        unsafe { $avx512($($arg),*) }
      } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA support verified at runtime above.
        unsafe { $avx2($($arg),*) }
      } else {
        $scalar($($arg),*)
      }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
      $scalar($($arg),*)
    }
  }};
}

/// `e^x` polynomial from `cpu::ops::exp` using `.mul_add` so `#[target_feature(enable =
/// "...,fma")]` functions emit hardware `vfmadd231ps` instead of separate multiply + add.
#[inline(always)]
fn exp_fma(x: f32) -> f32 {
  const MAGIC: f32 = 12582912.0;
  let x = x.clamp(-87.0, 88.0);
  let t = x.mul_add(std::f32::consts::LOG2_E, MAGIC);
  let n = t - MAGIC;
  let r = n.mul_add(2.121_944_4e-4, n.mul_add(-0.693_359_4, x));
  let p = (1.987_569_1e-4f32).mul_add(r, 1.398_199_9e-3);
  let p = p.mul_add(r, 8.333_452e-3);
  let p = p.mul_add(r, 4.166_579_6e-2);
  let p = p.mul_add(r, 0.166_666_65);
  let p = p.mul_add(r, 0.5);
  let p = p * (r * r);
  let scale = f32::from_bits(((t.to_bits() as i32 - 0x4B40_0000 + 127) << 23) as u32);
  (p + r + 1.0) * scale
}

/// Branchless vectorized sigmoid matching `1 / (1 + exp(-x))` via `exp_fma`.
#[inline(always)]
pub(super) fn fast_sigmoid_fma(x: f32) -> f32 {
  1.0 / (1.0 + exp_fma(-x))
}

/// Branchless vectorized `tanh(x) = 2 * sigmoid(2x) - 1` via `exp_fma`.
#[inline(always)]
pub(super) fn fast_tanh_fma(x: f32) -> f32 {
  2.0 / (1.0 + exp_fma(-2.0 * x)) - 1.0
}

/// Branchless vectorized sigmoid matching `1 / (1 + exp(-x))` via `cpu::ops::exp`.
#[inline(always)]
pub(super) fn fast_sigmoid(x: f32) -> f32 {
  1.0 / (1.0 + ops::exp(-x))
}

/// Prepacked row-panel linear layer `[n.div_ceil(NR)][k][NR]` for single-thread
/// AVX-512F/AVX2/NEON `product_bias` calls without thread-pool dispatch or per-call weight packing.
pub(super) struct PackedLinear {
  pub n: usize,
  pub k: usize,
  pub panels: Vec<f32>,
  pub bias: Vec<f32>,
}

/// Writes one logical output row `row_idx` of length `k` into packed panels
/// `[n.div_ceil(NR)][k][NR]`.
#[inline]
fn write_panel_row(panels: &mut [f32], k: usize, row_idx: usize, row: &[f32]) {
  let base = (row_idx / NR) * k * NR + (row_idx % NR);
  for (kk, &v) in row.iter().enumerate() {
    panels[base + kk * NR] = v;
  }
}

/// Streams one 2D GGUF weight tensor (`dims == [k, n]`) directly into `panels` starting at output
/// row `row_off`, using at most an `NR`-row read chunk (no full dense `n * k` `Vec<f32>`).
fn pack_tensor_into_panels(
  t: Tensor<'_>,
  k: usize,
  row_off: usize,
  panels: &mut [f32],
  row_scratch: &mut Vec<f32>,
) -> Result<()> {
  let n = t.dims[1];
  if k == 0 || n == 0 || !t.has_data() {
    return Ok(());
  }
  match t.ty {
    Type::F16 => {
      let row_bytes = k * 2;
      let mut r = 0usize;
      t.read(row_bytes.saturating_mul(NR).max(1), |_, piece| {
        for r_bytes in piece.chunks_exact(row_bytes) {
          let row_idx = row_off + r;
          let base = (row_idx / NR) * k * NR + (row_idx % NR);
          for (kk, b) in r_bytes.as_chunks::<2>().0.iter().enumerate() {
            panels[base + kk * NR] = half::f16::from_le_bytes(*b).to_f32();
          }
          r += 1;
        }
      })?;
      debug_assert_eq!(r, n);
      Ok(())
    }
    Type::F32 => {
      let row_bytes = k * 4;
      let mut r = 0usize;
      t.read(row_bytes.saturating_mul(NR).max(1), |_, piece| {
        for r_bytes in piece.chunks_exact(row_bytes) {
          let row_idx = row_off + r;
          let base = (row_idx / NR) * k * NR + (row_idx % NR);
          for (kk, b) in r_bytes.as_chunks::<4>().0.iter().enumerate() {
            panels[base + kk * NR] = f32::from_le_bytes(*b);
          }
          r += 1;
        }
      })?;
      debug_assert_eq!(r, n);
      Ok(())
    }
    _ => {
      let lin = Linear::new(&[t], Vec::new())?;
      row_scratch.resize(k, 0.0);
      for r in 0..n {
        lin.row_into(r, &mut row_scratch[..k]);
        write_panel_row(panels, k, row_off + r, &row_scratch[..k]);
      }
      Ok(())
    }
  }
}

impl PackedLinear {
  /// Packs row-major weights `[n, k]` and `bias` (`[n]`, or empty for zeros).
  pub fn from_row_major(w: &[f32], k: usize, n: usize, bias: Vec<f32>) -> Self {
    debug_assert_eq!(w.len(), n * k);
    let panels = if k > 0 && n > 0 { panels(w, k, n, k, k, false) } else { Vec::new() };
    let bias = if bias.is_empty() { vec![0.0; n] } else { bias };
    debug_assert_eq!(bias.len(), n);
    Self { n, k, panels, bias }
  }

  /// Packs a 2D GGUF weight tensor (`dims == [k, n]`) directly into row panels alongside `bias`
  /// (`[n]`, or empty for zeros), without allocating a full dense `Vec<f32>` temporary.
  pub fn from_tensor_with_bias(t: Tensor<'_>, bias: Vec<f32>) -> Result<Self> {
    if t.dims.len() != 2 {
      bail!("packed linear expects 2D weight tensor, got {:?}", t.dims);
    }
    let k = t.dims[0];
    let n = t.dims[1];
    if !bias.is_empty() && bias.len() != n {
      bail!("packed linear {k}->{n}: bias has {} values", bias.len());
    }
    let mut panels =
      if k > 0 && n > 0 { vec![0.0f32; n.div_ceil(NR) * k * NR] } else { Vec::new() };
    let mut row_scratch = Vec::new();
    pack_tensor_into_panels(t, k, 0, &mut panels, &mut row_scratch)?;
    let bias = if bias.is_empty() { vec![0.0; n] } else { bias };
    Ok(Self { n, k, panels, bias })
  }

  /// Concatenates multiple 2D GGUF weight tensors along the output dimension directly into one
  /// packed panel matrix without allocating a full dense `Vec<f32>` temporary.
  pub fn concat_tensors<const M: usize>(parts: [(Tensor<'_>, Vec<f32>); M]) -> Result<Self> {
    if M == 0 {
      return Ok(Self { n: 0, k: 0, panels: Vec::new(), bias: Vec::new() });
    }
    for (t, _) in &parts {
      if t.dims.len() != 2 {
        bail!("packed linear expects 2D weight tensor, got {:?}", t.dims);
      }
    }
    let k = parts[0].0.dims[0];
    let mut n = 0usize;
    for (t, b) in &parts {
      if t.dims[0] != k {
        bail!("concat packed linear input dim mismatch: got {}, expected {k}", t.dims[0]);
      }
      if !b.is_empty() && b.len() != t.dims[1] {
        bail!("concat packed linear {k}->{}: bias has {} values", t.dims[1], b.len());
      }
      n += t.dims[1];
    }
    let mut panels =
      if k > 0 && n > 0 { vec![0.0f32; n.div_ceil(NR) * k * NR] } else { Vec::new() };
    let mut bias = vec![0.0f32; n];
    let mut row_scratch = Vec::new();
    let mut off = 0usize;
    for (t, b) in parts {
      let rows = t.dims[1];
      pack_tensor_into_panels(t, k, off, &mut panels, &mut row_scratch)?;
      if !b.is_empty() {
        bias[off..off + rows].copy_from_slice(&b);
      }
      off += rows;
    }
    Ok(Self { n, k, panels, bias })
  }

  #[inline]
  pub fn forward(
    &self,
    x: &[f32],
    lda: usize,
    m: usize,
    out: &mut [f32],
    ldc: usize,
    ep: Epilogue,
  ) {
    product_bias(x, lda, m, &self.panels, self.n, self.k, &self.bias, out, ldc, ep);
  }
}

/// Transposes depthwise conv weights from ggml C-order `[channels, kernel]` to `[kernel, channels]`
/// so the inner loop over channels is contiguous SIMD.
pub(super) fn transpose_dw_weight(src: &[f32], channels: usize, kernel: usize) -> Vec<f32> {
  debug_assert_eq!(src.len(), channels * kernel);
  let mut dst = vec![0.0f32; channels * kernel];
  for ch in 0..channels {
    for k in 0..kernel {
      dst[k * channels + ch] = src[ch * kernel + k];
    }
  }
  dst
}

/// Computes single-pass `(mean, rstd)` in `f64` using 8-way accumulators.
#[inline(always)]
fn moments_f64_1pass(x: &[f32], eps: f32) -> (f32, f32) {
  let n = x.len() as f64;
  let (chunks, tail) = x.as_chunks::<8>();
  let mut s = [0.0f64; 8];
  let mut q = [0.0f64; 8];
  for c in chunks {
    for j in 0..8 {
      let v = c[j] as f64;
      s[j] += v;
      q[j] = v.mul_add(v, q[j]);
    }
  }
  let mut sum = (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]);
  let mut sum_sq = (q[0] + q[1]) + (q[2] + q[3]) + (q[4] + q[5]) + (q[6] + q[7]);
  for &v in tail {
    let d = v as f64;
    sum += d;
    sum_sq = d.mul_add(d, sum_sq);
  }
  let mean = sum / n;
  let var = (sum_sq / n - mean * mean).max(0.0);
  (mean as f32, 1.0 / (var as f32 + eps).sqrt())
}

/// Folds `row`'s `sum` and `sum_sq` into 16-lane `f32` accumulators and widens per row to `f64`.
#[inline(always)]
fn row_moments_f32_to_f64(row: &[f32]) -> (f64, f64) {
  let (chunks, tail) = row.as_chunks::<16>();
  let mut s = [0.0f32; 16];
  let mut q = [0.0f32; 16];
  for ch in chunks {
    for j in 0..16 {
      let v = ch[j];
      s[j] += v;
      q[j] = v.mul_add(v, q[j]);
    }
  }
  let mut sum = 0.0f64;
  let mut sum_sq = 0.0f64;
  for j in 0..16 {
    sum += s[j] as f64;
    sum_sq += q[j] as f64;
  }
  for &v in tail {
    let d = v as f64;
    sum += d;
    sum_sq = d.mul_add(d, sum_sq);
  }
  (sum, sum_sq)
}

#[inline(always)]
fn glob_ln_body(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
  if x.is_empty() {
    return;
  }
  let (mean, rstd) = moments_f64_1pass(x, eps);
  let c = weight.len();
  for row in x.chunks_exact_mut(c) {
    for ((v, &w), &b) in row.iter_mut().zip(weight).zip(bias) {
      *v = (*v - mean) * rstd * w + b;
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn glob_ln_avx2(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
  glob_ln_body(x, w, b, eps);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
fn glob_ln_avx512(x: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
  glob_ln_body(x, w, b, eps);
}

/// Single-group normalization (`GroupNorm(1, C, eps=1e-8)`) in place over `[spatial, C]`.
#[inline]
pub(super) fn glob_ln_inplace(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
  dispatch_simd!(glob_ln_body, glob_ln_avx2, glob_ln_avx512, x, weight, bias, eps);
}

#[inline(always)]
fn glob_ln_apply_moments_body(x: &mut [f32], weight: &[f32], bias: &[f32], mean: f32, rstd: f32) {
  let c = weight.len();
  for row in x.chunks_exact_mut(c) {
    for ((v, &w), &b) in row.iter_mut().zip(weight).zip(bias) {
      *v = (*v - mean) * rstd * w + b;
    }
  }
}

#[inline(always)]
fn glob_ln_prelu_body(x: &mut [f32], weight: &[f32], bias: &[f32], eps: f32, prelu: f32) {
  if x.is_empty() {
    return;
  }
  let (mean, rstd) = moments_f64_1pass(x, eps);
  let c = weight.len();
  for row in x.chunks_exact_mut(c) {
    for ((v, &w), &b) in row.iter_mut().zip(weight).zip(bias) {
      let y = (*v - mean) * rstd * w + b;
      *v = if y >= 0.0 { y } else { y * prelu };
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn glob_ln_prelu_avx2(x: &mut [f32], w: &[f32], b: &[f32], eps: f32, prelu: f32) {
  glob_ln_prelu_body(x, w, b, eps, prelu);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
fn glob_ln_prelu_avx512(x: &mut [f32], w: &[f32], b: &[f32], eps: f32, prelu: f32) {
  glob_ln_prelu_body(x, w, b, eps, prelu);
}

#[inline]
pub(super) fn glob_ln_prelu_inplace(x: &mut [f32], w: &[f32], b: &[f32], eps: f32, prelu: f32) {
  dispatch_simd!(glob_ln_prelu_body, glob_ln_prelu_avx2, glob_ln_prelu_avx512, x, w, b, eps, prelu);
}

/// Fused `local_normed = (local - mean) * rstd * w + b; local_normed * gate[src_i] + val[src_i]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ims_norm_fuse_body(
  out: &mut [f32],
  local_len: usize,
  c: usize,
  w: &[f32],
  b: &[f32],
  mean: f32,
  rstd: f32,
  g_gate: &[f32],
  g_val: &[f32],
  global_len: usize,
) {
  for i in 0..local_len {
    let src_i = nearest_index(i, local_len, global_len);
    let l_row = &mut out[i * c..][..c];
    let gg_row = &g_gate[src_i * c..][..c];
    let gv_row = &g_val[src_i * c..][..c];
    for (((lv, (&nw, &nb)), &gg), &gv) in
      l_row.iter_mut().zip(w.iter().zip(b)).zip(gg_row).zip(gv_row)
    {
      let normed = ((*lv - mean) * rstd).mul_add(nw, nb);
      *lv = normed.mul_add(gg, gv);
    }
  }
}

/// Fused `DwConv1d` returning `(out_len, sum_f64, sum_sq_f64)` directly in one pass while
/// keeping output rows hot in L1d.
#[inline(always)]
fn dw_conv_moments_body(
  conv: &DwConv1d,
  x: &[f32],
  len: usize,
  out: &mut [f32],
  relu: bool,
  compute_moments: bool,
) -> (usize, f64, f64) {
  let c = conv.channels;
  if len == 0 {
    return (0, 0.0, 0.0);
  }
  let out_len = conv.out_len(len);
  let out = &mut out[..out_len * c];
  let mut sum = 0.0f64;
  let mut sum_sq = 0.0f64;

  if conv.kernel == 1 && conv.stride == 1 && conv.pad == 0 {
    let w0 = &conv.weight[..c];
    for (dst, src) in out.chunks_exact_mut(c).zip(x.chunks_exact(c)) {
      if conv.has_bias {
        for (((dv, &wv), &sv), &bv) in dst.iter_mut().zip(w0).zip(src).zip(&conv.bias[..c]) {
          let v = wv.mul_add(sv, bv);
          *dv = if relu && v < 0.0 { 0.0 } else { v };
        }
      } else {
        for ((dv, &wv), &sv) in dst.iter_mut().zip(w0).zip(src) {
          let v = wv * sv;
          *dv = if relu && v < 0.0 { 0.0 } else { v };
        }
      }
      if compute_moments {
        let (rs, rq) = row_moments_f32_to_f64(dst);
        sum += rs;
        sum_sq += rq;
      }
    }
    return (out_len, sum, sum_sq);
  }

  let k = conv.kernel;
  let stride = conv.stride;
  let pad_i = conv.pad as isize;
  let len_i = len as isize;

  for lo in 0..out_len {
    let base_i = (lo * stride) as isize - pad_i;
    let dst = &mut out[lo * c..][..c];
    if base_i >= 0 && base_i + k as isize <= len_i && k == 5 {
      let li0 = base_i as usize;
      let w0 = &conv.weight[..c];
      let w1 = &conv.weight[c..2 * c];
      let w2 = &conv.weight[2 * c..3 * c];
      let w3 = &conv.weight[3 * c..4 * c];
      let w4 = &conv.weight[4 * c..5 * c];
      let s0 = &x[li0 * c..][..c];
      let s1 = &x[(li0 + 1) * c..][..c];
      let s2 = &x[(li0 + 2) * c..][..c];
      let s3 = &x[(li0 + 3) * c..][..c];
      let s4 = &x[(li0 + 4) * c..][..c];
      if conv.has_bias {
        for (dv, ((((b0, (wv0, sv0)), (wv1, sv1)), (wv2, sv2)), ((wv3, sv3), (wv4, sv4)))) in
          dst.iter_mut().zip(
            conv.bias[..c]
              .iter()
              .zip(w0.iter().zip(s0))
              .zip(w1.iter().zip(s1))
              .zip(w2.iter().zip(s2))
              .zip(w3.iter().zip(s3).zip(w4.iter().zip(s4))),
          )
        {
          let v = wv4.mul_add(
            *sv4,
            wv3.mul_add(*sv3, wv2.mul_add(*sv2, wv1.mul_add(*sv1, wv0.mul_add(*sv0, *b0)))),
          );
          *dv = if relu && v < 0.0 { 0.0 } else { v };
        }
      } else {
        for (dv, ((((wv0, sv0), (wv1, sv1)), (wv2, sv2)), ((wv3, sv3), (wv4, sv4)))) in
          dst.iter_mut().zip(
            w0.iter()
              .zip(s0)
              .zip(w1.iter().zip(s1))
              .zip(w2.iter().zip(s2))
              .zip(w3.iter().zip(s3).zip(w4.iter().zip(s4))),
          )
        {
          let v =
            wv4.mul_add(*sv4, wv3.mul_add(*sv3, wv2.mul_add(*sv2, wv1.mul_add(*sv1, *wv0 * *sv0))));
          *dv = if relu && v < 0.0 { 0.0 } else { v };
        }
      }
    } else {
      if conv.has_bias {
        dst.copy_from_slice(&conv.bias[..c]);
      } else {
        dst.fill(0.0);
      }
      for kk in 0..k {
        let li = base_i + kk as isize;
        if li < 0 || li >= len_i {
          continue;
        }
        let w_k = &conv.weight[kk * c..][..c];
        let src = &x[li as usize * c..][..c];
        for ((dv, &wv), &sv) in dst.iter_mut().zip(w_k).zip(src) {
          *dv = wv.mul_add(sv, *dv);
        }
      }
      if relu {
        for dv in dst.iter_mut() {
          if *dv < 0.0 {
            *dv = 0.0;
          }
        }
      }
    }

    if compute_moments {
      let (rs, rq) = row_moments_f32_to_f64(dst);
      sum += rs;
      sum_sq += rq;
    }
  }
  (out_len, sum, sum_sq)
}

#[inline(always)]
fn dw_conv_relu_body(conv: &DwConv1d, x: &[f32], len: usize, out: &mut [f32]) -> usize {
  dw_conv_moments_body(conv, x, len, out, true, false).0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dw_conv_relu_avx2(conv: &DwConv1d, x: &[f32], len: usize, out: &mut [f32]) -> usize {
  dw_conv_relu_body(conv, x, len, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
fn dw_conv_relu_avx512(conv: &DwConv1d, x: &[f32], len: usize, out: &mut [f32]) -> usize {
  dw_conv_relu_body(conv, x, len, out)
}

#[inline(always)]
fn dw_conv_norm_body(
  dcn: &DwConvNorm,
  x: &[f32],
  len: usize,
  out: &mut [f32],
  apply_sigmoid: bool,
) -> usize {
  let (out_len, sum, sum_sq) = dw_conv_moments_body(&dcn.conv, x, len, out, false, true);
  if out_len == 0 {
    return 0;
  }
  let n = (out_len * dcn.conv.channels) as f64;
  let mean_d = sum / n;
  let var_d = (sum_sq / n - mean_d * mean_d).max(0.0);
  let mean = mean_d as f32;
  let rstd = 1.0 / (var_d as f32 + 1e-8).sqrt();
  let c = dcn.conv.channels;
  let slice = &mut out[..out_len * c];
  if apply_sigmoid {
    for row in slice.chunks_exact_mut(c) {
      for ((v, &w), &b) in row.iter_mut().zip(&dcn.norm.weight).zip(&dcn.norm.bias) {
        *v = fast_sigmoid_fma(((*v - mean) * rstd).mul_add(w, b));
      }
    }
  } else {
    glob_ln_apply_moments_body(slice, &dcn.norm.weight, &dcn.norm.bias, mean, rstd);
  }
  out_len
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dw_conv_norm_avx2(dcn: &DwConvNorm, x: &[f32], len: usize, out: &mut [f32], sig: bool) -> usize {
  dw_conv_norm_body(dcn, x, len, out, sig)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
fn dw_conv_norm_avx512(
  dcn: &DwConvNorm,
  x: &[f32],
  len: usize,
  out: &mut [f32],
  sig: bool,
) -> usize {
  dw_conv_norm_body(dcn, x, len, out, sig)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ims_body(
  ims: &InjectionMultiSum,
  local: &[f32],
  local_len: usize,
  global: &[f32],
  global_len: usize,
  out: &mut [f32],
  tmp_gate: &mut [f32],
  tmp_val: &mut [f32],
) {
  let c = ims.local.conv.channels;
  // Gate (with fused sigmoid!) and val run on the small `global` tensor first.
  dw_conv_norm_body(&ims.gate, global, global_len, tmp_gate, true);
  dw_conv_norm_body(&ims.val, global, global_len, tmp_val, false);
  // Local dw_conv + single-pass moments, then fused normalize + gated sum.
  let (_, sum, sum_sq) = dw_conv_moments_body(&ims.local.conv, local, local_len, out, false, true);
  let n = (local_len * c) as f64;
  let mean_d = sum / n;
  let var_d = (sum_sq / n - mean_d * mean_d).max(0.0);
  let mean = mean_d as f32;
  let rstd = 1.0 / (var_d as f32 + 1e-8).sqrt();
  ims_norm_fuse_body(
    out,
    local_len,
    c,
    &ims.local.norm.weight,
    &ims.local.norm.bias,
    mean,
    rstd,
    &tmp_gate[..global_len * c],
    &tmp_val[..global_len * c],
    global_len,
  );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
fn ims_avx2(
  ims: &InjectionMultiSum,
  local: &[f32],
  local_len: usize,
  global: &[f32],
  global_len: usize,
  out: &mut [f32],
  tmp_gate: &mut [f32],
  tmp_val: &mut [f32],
) {
  ims_body(ims, local, local_len, global, global_len, out, tmp_gate, tmp_val);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
fn ims_avx512(
  ims: &InjectionMultiSum,
  local: &[f32],
  local_len: usize,
  global: &[f32],
  global_len: usize,
  out: &mut [f32],
  tmp_gate: &mut [f32],
  tmp_val: &mut [f32],
) {
  ims_body(ims, local, local_len, global, global_len, out, tmp_gate, tmp_val);
}

#[inline(always)]
fn prelu_ln_row_body(row: &mut [f32], prelu: f32, weight: &[f32], bias: &[f32], eps: f32) {
  let c = weight.len();
  if c == 4 {
    let mut v = [row[0], row[1], row[2], row[3]];
    for x in &mut v {
      if *x < 0.0 {
        *x *= prelu;
      }
    }
    let mean = (v[0] + v[1] + v[2] + v[3]) * 0.25;
    let d0 = v[0] - mean;
    let d1 = v[1] - mean;
    let d2 = v[2] - mean;
    let d3 = v[3] - mean;
    let rstd = 1.0 / ((d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * 0.25 + eps).sqrt();
    row[0] = d0 * rstd * weight[0] + bias[0];
    row[1] = d1 * rstd * weight[1] + bias[1];
    row[2] = d2 * rstd * weight[2] + bias[2];
    row[3] = d3 * rstd * weight[3] + bias[3];
    return;
  }
  let (chunks, tail) = row.as_chunks_mut::<16>();
  let mut s = [0.0f32; 16];
  let mut q = [0.0f32; 16];
  for ch in chunks {
    for j in 0..16 {
      let mut x = ch[j];
      if x < 0.0 {
        x *= prelu;
        ch[j] = x;
      }
      s[j] += x;
      q[j] = x.mul_add(x, q[j]);
    }
  }
  let mut sum = 0.0f32;
  let mut sum_sq = 0.0f32;
  for j in 0..16 {
    sum += s[j];
    sum_sq += q[j];
  }
  for x in tail {
    if *x < 0.0 {
      *x *= prelu;
    }
    sum += *x;
    sum_sq = (*x).mul_add(*x, sum_sq);
  }
  let inv_c = 1.0 / c as f32;
  let mean = sum * inv_c;
  let var = mean.mul_add(-mean, sum_sq * inv_c).max(0.0);
  let rstd = 1.0 / (var + eps).sqrt();
  for ((x, &w), &b) in row.iter_mut().zip(weight).zip(bias) {
    *x = ((*x - mean) * rstd).mul_add(w, b);
  }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn qkv_postprocess_body(
  head: &AttentionHead2d,
  out_qkv: &mut [f32],
  qkv_n: usize,
  hc: usize,
  vh: usize,
  qc: &mut [f32],
  kc: &mut [f32],
  vc: &mut [f32],
  s_off: usize,
  m: usize,
) {
  for r in 0..m {
    let row = &mut out_qkv[r * qkv_n..][..qkv_n];
    let (qr, rest) = row.split_at_mut(hc);
    let (kr, vr) = rest.split_at_mut(hc);
    prelu_ln_row_body(qr, head.q_prelu, &head.q_norm_w, &head.q_norm_b, 1e-5);
    prelu_ln_row_body(kr, head.k_prelu, &head.k_norm_w, &head.k_norm_b, 1e-5);
    prelu_ln_row_body(vr, head.v_prelu, &head.v_norm_w, &head.v_norm_b, 1e-5);
    let idx = s_off + r;
    qc[idx * hc..][..hc].copy_from_slice(qr);
    kc[idx * hc..][..hc].copy_from_slice(kr);
    vc[idx * vh..][..vh].copy_from_slice(vr);
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
fn qkv_postprocess_avx2(
  head: &AttentionHead2d,
  out_qkv: &mut [f32],
  qkv_n: usize,
  hc: usize,
  vh: usize,
  qc: &mut [f32],
  kc: &mut [f32],
  vc: &mut [f32],
  s_off: usize,
  m: usize,
) {
  qkv_postprocess_body(head, out_qkv, qkv_n, hc, vh, qc, kc, vc, s_off, m);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
fn qkv_postprocess_avx512(
  head: &AttentionHead2d,
  out_qkv: &mut [f32],
  qkv_n: usize,
  hc: usize,
  vh: usize,
  qc: &mut [f32],
  kc: &mut [f32],
  vc: &mut [f32],
  s_off: usize,
  m: usize,
) {
  qkv_postprocess_body(head, out_qkv, qkv_n, hc, vh, qc, kc, vc, s_off, m);
}

#[inline(always)]
fn out_proj_post_body(buf: &mut [f32], dst: &mut [f32], prelu: f32, w: &[f32], b: &[f32]) {
  let d = w.len();
  for (br, dr) in buf.chunks_exact_mut(d).zip(dst.chunks_exact_mut(d)) {
    prelu_ln_row_body(br, prelu, w, b, 1e-5);
    for (dv, &bv) in dr.iter_mut().zip(&*br) {
      *dv += bv;
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn out_proj_post_avx2(buf: &mut [f32], dst: &mut [f32], prelu: f32, w: &[f32], b: &[f32]) {
  out_proj_post_body(buf, dst, prelu, w, b);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
fn out_proj_post_avx512(buf: &mut [f32], dst: &mut [f32], prelu: f32, w: &[f32], b: &[f32]) {
  out_proj_post_body(buf, dst, prelu, w, b);
}

#[inline(always)]
fn prelu_body(x: &mut [f32], alpha: f32) {
  for v in x {
    if *v < 0.0 {
      *v *= alpha;
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn prelu_avx2(x: &mut [f32], alpha: f32) {
  prelu_body(x, alpha);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
fn prelu_avx512(x: &mut [f32], alpha: f32) {
  prelu_body(x, alpha);
}

#[inline]
pub(super) fn prelu_inplace(x: &mut [f32], alpha: f32) {
  dispatch_simd!(prelu_body, prelu_avx2, prelu_avx512, x, alpha);
}

#[inline(always)]
fn concat_body(weight: &[f32], bias: &[f32], prelu: f32, mc: &[f32], xc: &mut [f32], dim: usize) {
  for (x_row, m_row) in xc.chunks_exact_mut(dim).zip(mc.chunks_exact(dim)) {
    for c in 0..dim {
      let v = ops::fma(weight[c], m_row[c] + x_row[c], bias[c]);
      x_row[c] = if v >= 0.0 { v } else { prelu * v };
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn concat_avx2(w: &[f32], b: &[f32], p: f32, mc: &[f32], xc: &mut [f32], dim: usize) {
  concat_body(w, b, p, mc, xc, dim);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
fn concat_avx512(w: &[f32], b: &[f32], p: f32, mc: &[f32], xc: &mut [f32], dim: usize) {
  concat_body(w, b, p, mc, xc, dim);
}

#[inline(always)]
fn ln_add_body(sc: &[f32], w: &[f32], b: &[f32], xc: &mut [f32]) {
  let d = w.len();
  let inv_d = 1.0 / d as f32;
  for (sr, xr) in sc.chunks_exact(d).zip(xc.chunks_exact_mut(d)) {
    let (chunks, tail) = sr.as_chunks::<16>();
    let mut s = [0.0f32; 16];
    let mut q = [0.0f32; 16];
    for ch in chunks {
      for j in 0..16 {
        let v = ch[j];
        s[j] += v;
        q[j] = v.mul_add(v, q[j]);
      }
    }
    let mut sum = 0.0f32;
    let mut sum_sq = 0.0f32;
    for j in 0..16 {
      sum += s[j];
      sum_sq += q[j];
    }
    for &v in tail {
      sum += v;
      sum_sq = v.mul_add(v, sum_sq);
    }
    let mean = sum * inv_d;
    let var = mean.mul_add(-mean, sum_sq * inv_d).max(0.0);
    let rstd = 1.0 / (var + 1e-5).sqrt();
    for (((xv, &sv), &wv), &bv) in xr.iter_mut().zip(sr).zip(w).zip(b) {
      *xv += ((sv - mean) * rstd).mul_add(wv, bv);
    }
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn ln_add_avx2(sc: &[f32], w: &[f32], b: &[f32], xc: &mut [f32]) {
  ln_add_body(sc, w, b, xc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
fn ln_add_avx512(sc: &[f32], w: &[f32], b: &[f32], xc: &mut [f32]) {
  ln_add_body(sc, w, b, xc);
}

#[inline(always)]
fn softmax_rows_body(s_blk: &mut [f32], scores_ld: usize, seq_len: usize, scale: f32) {
  for row in s_blk.chunks_exact_mut(scores_ld) {
    let (valid, pad) = row.split_at_mut(seq_len);
    ops::softmax_row(valid, scale);
    pad.fill(0.0);
  }
}

/// `GlobLN(C) = GroupNorm(1, C, eps=1e-8)`.
pub struct GlobLn {
  pub weight: Vec<f32>,
  pub bias: Vec<f32>,
}

/// Depthwise 1D convolution over `[len, channels]` with symmetric zero padding.
/// `weight` is stored transposed as `[kernel, channels]` for contiguous channel SIMD.
pub struct DwConv1d {
  pub channels: usize,
  pub kernel: usize,
  pub stride: usize,
  pub pad: usize,
  pub weight: Vec<f32>, // [kernel, channels]
  pub bias: Vec<f32>,   // [channels] (zeros when !has_bias)
  pub has_bias: bool,
}

impl DwConv1d {
  #[inline]
  pub fn out_len(&self, len: usize) -> usize {
    if len == 0 { 0 } else { (len + 2 * self.pad - self.kernel) / self.stride + 1 }
  }
}

/// Depthwise `Conv1d` + `GlobLN(C)`.
pub struct DwConvNorm {
  pub conv: DwConv1d,
  pub norm: GlobLn,
}

impl DwConvNorm {
  #[inline]
  pub fn forward_into(&self, x: &[f32], len: usize, out: &mut [f32]) -> usize {
    dispatch_simd!(
      dw_conv_norm_body,
      dw_conv_norm_avx2,
      dw_conv_norm_avx512,
      self,
      x,
      len,
      out,
      false
    )
  }
}

/// `Mlp` global attention block inside `UConvBlock`.
pub struct GlobalAttMlp {
  pub fc1: PackedLinear,
  pub fc1_norm: GlobLn,
  pub dw: DwConv1d,
  pub fc2: PackedLinear,
  pub fc2_norm: GlobLn,
}

impl GlobalAttMlp {
  pub fn forward_into(&self, x: &[f32], len: usize, tmp: &mut [f32], out: &mut [f32]) {
    let h = self.fc1.n;
    let y = &mut tmp[..len * h];
    self.fc1.forward(x, h, len, y, h, Epilogue::Bias);
    glob_ln_inplace(y, &self.fc1_norm.weight, &self.fc1_norm.bias, 1e-8);
    let z_len = dispatch_simd!(
      dw_conv_relu_body,
      dw_conv_relu_avx2,
      dw_conv_relu_avx512,
      &self.dw,
      y,
      len,
      out
    );
    let z = &out[..z_len * h];
    let out2 = &mut tmp[..z_len * self.fc2.n];
    self.fc2.forward(z, h, z_len, out2, self.fc2.n, Epilogue::Bias);
    glob_ln_inplace(out2, &self.fc2_norm.weight, &self.fc2_norm.bias, 1e-8);
    out[..z_len * self.fc2.n].copy_from_slice(out2);
  }
}

/// Gated multi-scale fusion block (`InjectionMultiSum`): `local * sigmoid(gate(g)) + val(g)`.
pub struct InjectionMultiSum {
  pub local: DwConvNorm,
  pub gate: DwConvNorm,
  pub val: DwConvNorm,
}

impl InjectionMultiSum {
  #[allow(clippy::too_many_arguments)]
  #[inline]
  pub fn forward_into(
    &self,
    local: &[f32],
    local_len: usize,
    global: &[f32],
    global_len: usize,
    out: &mut [f32],
    tmp_gate: &mut [f32],
    tmp_val: &mut [f32],
  ) {
    dispatch_simd!(
      ims_body, ims_avx2, ims_avx512, self, local, local_len, global, global_len, out, tmp_gate,
      tmp_val
    );
  }
}

/// Reusable per-worker scratch buffers for [`UConvBlock`].
#[derive(Default)]
pub struct UConvScratch {
  proj: Vec<f32>,
  spp_bufs: Vec<Vec<f32>>,
  fused_bufs: Vec<Vec<f32>>,
  spp_lens: Vec<usize>,
  global_f: Vec<f32>,
  tmp_a: Vec<f32>,
  tmp_b: Vec<f32>,
}

impl UConvScratch {
  fn ensure(&mut self, depth: usize, len: usize, h: usize) {
    if self.spp_bufs.len() < depth {
      self.spp_bufs.resize_with(depth, Vec::new);
      self.fused_bufs.resize_with(depth, Vec::new);
    }
    if self.spp_lens.len() < depth {
      self.spp_lens.resize(depth, 0);
    }
    let sz = len * h;
    if self.proj.len() < sz {
      self.proj.resize(sz, 0.0);
    }
    if self.tmp_a.len() < sz {
      self.tmp_a.resize(sz, 0.0);
    }
    if self.tmp_b.len() < sz {
      self.tmp_b.resize(sz, 0.0);
    }
  }
}

/// Multi-scale `UConvBlock` operating over sequences `[len, D]` with hidden width `H`.
pub struct UConvBlock {
  pub dim: usize,
  pub hidden: usize,
  pub depth: usize,
  pub proj_in: PackedLinear,
  pub in_norm: GlobLn,
  pub in_prelu: f32,
  pub spp: Vec<DwConvNorm>,         // len = depth
  pub globalatt: GlobalAttMlp,      // global context MLP
  pub fuse: Vec<InjectionMultiSum>, // len = depth (kernel=1)
  pub last: Vec<InjectionMultiSum>, // len = depth - 1 (kernel=5)
  pub proj_out: PackedLinear,
}

impl UConvBlock {
  /// Applies `UConvBlock` out-of-place (`out = proj_out(...) + x`).
  pub fn forward_seq_into(
    &self,
    x: &[f32],
    len: usize,
    out: &mut [f32],
    scratch: &mut UConvScratch,
  ) {
    let d = self.dim;
    let h = self.hidden;
    if len == 0 {
      return;
    }
    scratch.ensure(self.depth, len, h);

    let proj = &mut scratch.proj[..len * h];
    self.proj_in.forward(x, d, len, proj, h, Epilogue::Bias);
    glob_ln_prelu_inplace(proj, &self.in_norm.weight, &self.in_norm.bias, 1e-8, self.in_prelu);

    let mut cur_len = len;
    for l in 0..self.depth {
      let next_len = self.spp[l].conv.out_len(cur_len);
      if scratch.spp_bufs[l].len() < next_len * h {
        scratch.spp_bufs[l].resize(next_len * h, 0.0);
      }
      if l == 0 {
        self.spp[l].forward_into(&scratch.proj[..cur_len * h], cur_len, &mut scratch.spp_bufs[0]);
      } else {
        let (prev_slice, cur_slice) = scratch.spp_bufs.split_at_mut(l);
        self.spp[l].forward_into(&prev_slice[l - 1][..cur_len * h], cur_len, &mut cur_slice[0]);
      }
      scratch.spp_lens[l] = next_len;
      cur_len = next_len;
    }

    let global_len = scratch.spp_lens[self.depth - 1];
    let g_sz = global_len * h;
    if scratch.global_f.len() < g_sz {
      scratch.global_f.resize(g_sz, 0.0);
    }
    let global_f = &mut scratch.global_f[..g_sz];
    global_f.fill(0.0);
    for l in 0..self.depth {
      adaptive_avg_pool1d_add(
        &scratch.spp_bufs[l][..scratch.spp_lens[l] * h],
        scratch.spp_lens[l],
        h,
        global_f,
        global_len,
      );
    }
    self.globalatt.forward_into(
      global_f,
      global_len,
      &mut scratch.tmp_a[..g_sz],
      &mut scratch.tmp_b[..g_sz],
    );
    let global_ctx = &scratch.tmp_b[..g_sz];

    for l in 0..self.depth {
      let loc_len = scratch.spp_lens[l];
      if scratch.fused_bufs[l].len() < loc_len * h {
        scratch.fused_bufs[l].resize(loc_len * h, 0.0);
      }
      self.fuse[l].forward_into(
        &scratch.spp_bufs[l][..loc_len * h],
        loc_len,
        global_ctx,
        global_len,
        &mut scratch.fused_bufs[l],
        &mut scratch.global_f,
        &mut scratch.proj,
      );
    }

    let acc_len = self.decode_last_into(scratch);
    let slot = self.decode_last_slot();
    let decoded = &scratch.spp_bufs[slot][..acc_len * h];

    let dst = &mut out[..len * d];
    dst.copy_from_slice(&x[..len * d]);
    self.proj_out.forward(decoded, h, len, dst, d, Epilogue::Residual(1.0));
  }

  #[inline]
  fn decode_last_slot(&self) -> usize {
    (self.depth - 2) & 1
  }

  /// Runs `last_layer` into `scratch.spp_bufs[0..2]` ping-pong slots.
  ///
  /// QUIRK (verified against upstream `JusperLee/DBS-TIGER-DnR` @ `22da7d4cd3`): when
  /// `i == depth - 2` (`i = 3` for `depth = 5`), the second argument is `fused[i - 1]`
  /// (`fused[2]`), NOT `fused[depth - 1]` (`fused[4]`).
  fn decode_last_into(&self, scratch: &mut UConvScratch) -> usize {
    let h = self.hidden;
    let mut cur_slot = 0usize;
    let mut acc_len = 0usize;
    for i in (0..self.depth - 1).rev() {
      let loc_len = scratch.spp_lens[i];
      let loc = &scratch.fused_bufs[i][..loc_len * h];
      if i == self.depth - 2 {
        let quirk_len = scratch.spp_lens[i - 1];
        let quirk_src = &scratch.fused_bufs[i - 1][..quirk_len * h];
        if scratch.spp_bufs[0].len() < loc_len * h {
          scratch.spp_bufs[0].resize(loc_len * h, 0.0);
        }
        self.last[i].forward_into(
          loc,
          loc_len,
          quirk_src,
          quirk_len,
          &mut scratch.spp_bufs[0],
          &mut scratch.tmp_a,
          &mut scratch.tmp_b,
        );
        cur_slot = 0;
      } else {
        let dst_slot = cur_slot ^ 1;
        if scratch.spp_bufs[dst_slot].len() < loc_len * h {
          scratch.spp_bufs[dst_slot].resize(loc_len * h, 0.0);
        }
        let (s0, s1) = scratch.spp_bufs.split_at_mut(1);
        let (src, dst) = if cur_slot == 0 {
          (&s0[0][..acc_len * h], &mut s1[0][..loc_len * h])
        } else {
          (&s1[0][..acc_len * h], &mut s0[0][..loc_len * h])
        };
        self.last[i].forward_into(
          loc,
          loc_len,
          src,
          acc_len,
          dst,
          &mut scratch.tmp_a,
          &mut scratch.tmp_b,
        );
        cur_slot = dst_slot;
      }
      acc_len = loc_len;
    }
    debug_assert_eq!(cur_slot, self.decode_last_slot());
    acc_len
  }

  #[cfg(test)]
  pub(crate) fn decode_last_layers(&self, fused: &[(Vec<f32>, usize)]) -> Vec<f32> {
    let mut scratch = UConvScratch::default();
    let len0 = fused[0].1;
    scratch.ensure(self.depth, len0, self.hidden);
    for (i, (data, l)) in fused.iter().enumerate() {
      scratch.fused_bufs[i] = data.clone();
      scratch.spp_lens[i] = *l;
    }
    let acc_len = self.decode_last_into(&mut scratch);
    let slot = self.decode_last_slot();
    scratch.spp_bufs[slot][..acc_len * self.hidden].to_vec()
  }
}

/// `ATTConvActNorm`: `Conv1x1(in -> out, bias=true) -> PReLU(1) -> LayerNorm4D((out, 1),
/// eps=1e-5)`.
pub struct AttConvActNorm {
  pub linear: PackedLinear,
  pub norm_w: Vec<f32>,
  pub norm_b: Vec<f32>,
  pub prelu: f32,
}

/// One head of `MultiHeadSelfAttention2D` with `[q | k | v]` fused into one packed matrix.
pub struct AttentionHead2d {
  pub qkv: PackedLinear, // D -> 2 * hid_chan + v_head
  pub q_norm_w: Vec<f32>,
  pub q_norm_b: Vec<f32>,
  pub q_prelu: f32,
  pub k_norm_w: Vec<f32>,
  pub k_norm_b: Vec<f32>,
  pub k_prelu: f32,
  pub v_norm_w: Vec<f32>,
  pub v_norm_b: Vec<f32>,
  pub v_prelu: f32,
}

/// Reusable scratch buffers shared across all heads, both paths, and all separator iterations.
#[derive(Default)]
pub(super) struct MhsaScratch {
  q_buf: Vec<f32>,    // [other_len, seq_len, hc]
  k_buf: Vec<f32>,    // [other_len, seq_len, hc]
  v_buf: Vec<f32>,    // [other_len, seq_len, vh]
  k_panels: Vec<f32>, // [seq_len.div_ceil(NR), qk_dim, NR]
  scores: Vec<f32>,   // [seq_len, scores_ld]
}

#[derive(Default)]
struct ScoreVScratch {
  v_strip: Vec<f32>,
  ctx_blk: Vec<f32>,
}

/// `MultiHeadSelfAttention2D` operating directly on `[other_len, seq_len, dim]` layout so the
/// preceding `UConvBlock` runs contiguously with only one full transpose per path.
pub struct Mhsa2d {
  pub dim: usize,
  pub hid_chan: usize,
  pub v_head: usize,
  pub heads: Vec<AttentionHead2d>,
  pub out_proj: AttConvActNorm, // D -> D
}

impl Mhsa2d {
  /// Runs 2D self-attention in place over `x` (`[other_len, seq_len, dim]`), using `concat`
  /// (`[other_len * seq_len * dim]`) as temporary head concatenation storage.
  pub(super) fn forward_inplace(
    &self,
    x: &mut [f32],
    seq_len: usize,
    other_len: usize,
    concat: &mut [f32],
    scratch: &mut MhsaScratch,
  ) {
    let d = self.dim;
    let total = seq_len * other_len;
    if total == 0 {
      return;
    }

    let hc = self.hid_chan;
    let vh = self.v_head;
    let qk_dim = hc * other_len;
    let qkv_n = 2 * hc + vh;
    let scale = 1.0 / (qk_dim as f32).sqrt();
    let scores_ld = seq_len.next_multiple_of(NR);
    let k_panels_len = seq_len.div_ceil(NR) * qk_dim * NR;

    if scratch.q_buf.len() < other_len * seq_len * hc {
      scratch.q_buf.resize(other_len * seq_len * hc, 0.0);
    }
    if scratch.k_buf.len() < other_len * seq_len * hc {
      scratch.k_buf.resize(other_len * seq_len * hc, 0.0);
    }
    if scratch.v_buf.len() < other_len * seq_len * vh {
      scratch.v_buf.resize(other_len * seq_len * vh, 0.0);
    }
    if scratch.k_panels.len() < k_panels_len {
      scratch.k_panels.resize(k_panels_len, 0.0);
    }
    if scratch.scores.len() < seq_len * scores_ld {
      scratch.scores.resize(seq_len * scores_ld, 0.0);
    }

    const QKV_ROWS: usize = 24;
    const Q_BLK: usize = 24;
    const V_STRIP_PANELS: usize = 2; // 32 cols = exact tile_f32_avx512_x2 width.

    let x_ro = &*x;
    let n_threads = crate::cpu::threads().max(1);
    let o_grp = other_len.div_ceil(n_threads * 2).max(4).min(other_len);

    for (h_idx, head) in self.heads.iter().enumerate() {
      // 1. Fused Q/K/V projection + PReLU + LayerNorm4D straight into `[other_len, seq_len, c]`.
      let q_chunks = scratch.q_buf[..other_len * seq_len * hc].chunks_exact_mut(seq_len * hc);
      let k_chunks = scratch.k_buf[..other_len * seq_len * hc].chunks_exact_mut(seq_len * hc);
      let v_chunks = scratch.v_buf[..other_len * seq_len * vh].chunks_exact_mut(seq_len * vh);
      let x_chunks = x_ro.chunks_exact(seq_len * d);
      par_each(
        x_chunks.zip(q_chunks.zip(k_chunks.zip(v_chunks))),
        || vec![0.0f32; QKV_ROWS * qkv_n],
        |tmp, (xc, (qc, (kc, vc)))| {
          let mut s = 0usize;
          while s < seq_len {
            let m = QKV_ROWS.min(seq_len - s);
            let out_qkv = &mut tmp[..m * qkv_n];
            head.qkv.forward(&xc[s * d..], d, m, out_qkv, qkv_n, Epilogue::Bias);
            dispatch_simd!(
              qkv_postprocess_body,
              qkv_postprocess_avx2,
              qkv_postprocess_avx512,
              head,
              out_qkv,
              qkv_n,
              hc,
              vh,
              qc,
              kc,
              vc,
              s,
              m
            );
            s += m;
          }
        },
      );

      // 2. Pack K panels from `[other_len, seq_len, hc]` in parallel across `NR`-col panels of K^T.
      let k_buf = &scratch.k_buf[..other_len * seq_len * hc];
      par_each(
        scratch.k_panels[..k_panels_len].chunks_exact_mut(qk_dim * NR).enumerate(),
        || (),
        |_, (p, panel)| {
          let s0 = p * NR;
          let valid = NR.min(seq_len - s0);
          for o in 0..other_len {
            let o_k = &k_buf[o * seq_len * hc + s0 * hc..];
            let p_base = o * hc * NR;
            for j in 0..valid {
              let kr = &o_k[j * hc..][..hc];
              for c in 0..hc {
                panel[p_base + c * NR + j] = kr[c];
              }
            }
            if valid < NR {
              for c in 0..hc {
                panel[p_base + c * NR + valid..][..NR - valid].fill(0.0);
              }
            }
          }
        },
      );

      // 3. Gather Q block `[Q_BLK, other_len * hc]` -> Q @ K^T -> softmax_row + zero padding.
      let q_buf = &scratch.q_buf[..other_len * seq_len * hc];
      let k_panels = &scratch.k_panels[..k_panels_len];
      par_each(
        scratch.scores[..seq_len * scores_ld].chunks_mut(Q_BLK * scores_ld).enumerate(),
        || vec![0.0f32; Q_BLK * qk_dim],
        |q_blk, (bi, s_blk)| {
          let s0 = bi * Q_BLK;
          let m = s_blk.len() / scores_ld;
          for r in 0..m {
            let q_dst = &mut q_blk[r * qk_dim..][..qk_dim];
            let s = s0 + r;
            for o in 0..other_len {
              q_dst[o * hc..][..hc].copy_from_slice(&q_buf[(o * seq_len + s) * hc..][..hc]);
            }
          }
          product(&q_blk[..m * qk_dim], qk_dim, m, k_panels, qk_dim, s_blk, scores_ld);
          softmax_rows_body(s_blk, scores_ld, seq_len, scale);
        },
      );

      // 4. scores @ V partitioned across disjoint `o` groups (`[o_grp, seq_len, vh]`): packs only a
      //    32-col L2-hot strip from contiguous `vh`-wide rows (no `v_panels` buffer, zero TLB
      //    thrashing, zero cross-thread writes in `concat`).
      let scores = &scratch.scores[..seq_len * scores_ld];
      let v_buf = &scratch.v_buf[..other_len * seq_len * vh];
      let ch_off = h_idx * vh;
      let panel_stride = seq_len * NR;
      let max_strip = V_STRIP_PANELS * NR;
      par_each(
        concat[..total * d].chunks_mut(o_grp * seq_len * d).zip(v_buf.chunks(o_grp * seq_len * vh)),
        ScoreVScratch::default,
        |sc, (c_grp, v_grp)| {
          let m_o = c_grp.len() / (seq_len * d);
          let v_cols = m_o * vh;
          if sc.v_strip.len() < max_strip * seq_len {
            sc.v_strip.resize(max_strip * seq_len, 0.0);
          }
          if sc.ctx_blk.len() < seq_len * max_strip {
            sc.ctx_blk.resize(seq_len * max_strip, 0.0);
          }
          let mut col0 = 0usize;
          while col0 < v_cols {
            let strip_w = max_strip.min(v_cols - col0);
            let np = strip_w.div_ceil(NR);
            let ld_out = np * NR;
            let bp = &mut sc.v_strip[..np * panel_stride];
            // Pack `strip_w` columns sequentially per `s` from `v_grp` (`[m_o, seq_len, vh]`).
            for s in 0..seq_len {
              let mut j = 0usize;
              let mut col = col0;
              while j < strip_w {
                let lo = col / vh;
                let ov = col % vh;
                let take = (vh - ov).min(strip_w - j);
                let src = &v_grp[(lo * seq_len + s) * vh + ov..][..take];
                for (t, &sv) in src.iter().enumerate() {
                  let jj = j + t;
                  bp[(jj / NR) * panel_stride + s * NR + (jj % NR)] = sv;
                }
                j += take;
                col += take;
              }
            }
            if strip_w < ld_out {
              let last_p = np - 1;
              let rem_start = strip_w - last_p * NR;
              let p_base = last_p * panel_stride;
              for s in 0..seq_len {
                bp[p_base + s * NR + rem_start..][..NR - rem_start].fill(0.0);
              }
            }

            let ctx = &mut sc.ctx_blk[..seq_len * ld_out];
            product(scores, scores_ld, seq_len, bp, seq_len, ctx, ld_out);

            // Unpack directly into contiguous `[m_o, seq_len, d]` slice.
            for s in 0..seq_len {
              let ctx_row = &ctx[s * ld_out..][..strip_w];
              let mut col = col0;
              let end = col0 + strip_w;
              while col < end {
                let lo = col / vh;
                let ov = col % vh;
                let take = (vh - ov).min(end - col);
                let dst = &mut c_grp[(lo * seq_len + s) * d + ch_off + ov..][..take];
                dst.copy_from_slice(&ctx_row[col - col0..][..take]);
                col += take;
              }
            }
            col0 += strip_w;
          }
        },
      );
    }

    // 5. Output projection + PReLU + LayerNorm4D + residual added directly into `x`.
    let out_rows = 96usize;
    par_each(
      concat[..total * d].chunks(out_rows * d).zip(x.chunks_mut(out_rows * d)),
      || vec![0.0f32; out_rows * d],
      |tmp, (src, dst)| {
        let m = src.len() / d;
        let buf = &mut tmp[..m * d];
        self.out_proj.linear.forward(src, d, m, buf, d, Epilogue::Bias);
        dispatch_simd!(
          out_proj_post_body,
          out_proj_post_avx2,
          out_proj_post_avx512,
          buf,
          dst,
          self.out_proj.prelu,
          &self.out_proj.norm_w,
          &self.out_proj.norm_b
        );
      },
    );
  }
}

/// One recurrent path (`freq_path` or `frame_path`):
/// `LayerNorm4D(Mhsa2d(UConvBlock(x))) + x`.
pub struct SeparatorPath {
  pub uconv: UConvBlock,
  pub attn: Mhsa2d,
  pub norm_w: Vec<f32>,
  pub norm_b: Vec<f32>,
}

/// Depthwise `Conv2d(D, D, 1, groups=D, bias=true) + PReLU(1)` mixing `mixture + x`.
pub struct ConcatBlock {
  pub weight: Vec<f32>, // [D]
  pub bias: Vec<f32>,   // [D]
  pub prelu: f32,
}

impl ConcatBlock {
  pub fn forward_inplace(&self, mixture: &[f32], x: &mut [f32], dim: usize) {
    let rows = (x.len() / dim).div_ceil(crate::cpu::threads() * 2).max(256);
    par_each(
      x.chunks_mut(rows * dim).zip(mixture.chunks(rows * dim)),
      || (),
      |_, (xc, mc)| {
        dispatch_simd!(
          concat_body,
          concat_avx2,
          concat_avx512,
          &self.weight,
          &self.bias,
          self.prelu,
          mc,
          xc,
          dim
        );
      },
    );
  }
}

/// Weight-shared `n_iter` recurrent dual-path separator.
pub struct Separator {
  pub dim: usize,
  pub n_iter: usize,
  pub concat: ConcatBlock,
  pub freq_path: SeparatorPath,
  pub frame_path: SeparatorPath,
}

impl Separator {
  /// Separates mixture token features `[n_bands, n_frames, dim]`, reusing 3 working tensors
  /// (`x`, `buf_a`, `buf_b`) and running only **2 full transposes per iteration** (1 per path).
  pub fn forward(&self, mixture: &[f32], n_bands: usize, n_frames: usize) -> Vec<f32> {
    let d = self.dim;
    let total = n_bands * n_frames;
    if total == 0 {
      return Vec::new();
    }
    let len = mixture.len();
    let mut x = mixture.to_vec();
    let mut buf_a = vec![0.0f32; len];
    let mut buf_b = vec![0.0f32; len];
    let mut mhsa_scratch = MhsaScratch::default();

    for iter in 0..self.n_iter {
      if iter > 0 {
        self.concat.forward_inplace(mixture, &mut x, d);
      }

      // freq_path: transpose x [B, T, D] -> [T, B, D] once, then UConv + MHSA + LN stay [T, B, D].
      transpose_btd_par(&x, n_bands, n_frames, d, &mut buf_a);
      std::mem::swap(&mut x, &mut buf_a);
      par_each(
        x.chunks_exact(n_bands * d).zip(buf_b.chunks_exact_mut(n_bands * d)),
        UConvScratch::default,
        |sc, (src, dst)| {
          self.freq_path.uconv.forward_seq_into(src, n_bands, dst, sc);
        },
      );
      self.freq_path.attn.forward_inplace(
        &mut buf_b,
        n_bands,
        n_frames,
        &mut buf_a,
        &mut mhsa_scratch,
      );
      layer_norm_add_res_par(&buf_b, (&self.freq_path.norm_w, &self.freq_path.norm_b), &mut x);

      // frame_path: transpose x [T, B, D] -> [B, T, D] once, then UConv + MHSA + LN stay [B, T, D].
      transpose_btd_par(&x, n_frames, n_bands, d, &mut buf_a);
      std::mem::swap(&mut x, &mut buf_a);
      par_each(
        x.chunks_exact(n_frames * d).zip(buf_b.chunks_exact_mut(n_frames * d)),
        UConvScratch::default,
        |sc, (src, dst)| {
          self.frame_path.uconv.forward_seq_into(src, n_frames, dst, sc);
        },
      );
      self.frame_path.attn.forward_inplace(
        &mut buf_b,
        n_frames,
        n_bands,
        &mut buf_a,
        &mut mhsa_scratch,
      );
      layer_norm_add_res_par(&buf_b, (&self.frame_path.norm_w, &self.frame_path.norm_b), &mut x);
    }
    x
  }
}

/// Computes `x[i] += LayerNorm(src[i], eps=1e-5)` in parallel over rows.
pub(super) fn layer_norm_add_res_par(src: &[f32], (w, b): (&[f32], &[f32]), x: &mut [f32]) {
  let d = w.len();
  let rows = (src.len() / d).div_ceil(crate::cpu::threads() * 2).max(256);
  par_each(
    src.chunks(rows * d).zip(x.chunks_mut(rows * d)),
    || (),
    |_, (sc, xc)| {
      dispatch_simd!(ln_add_body, ln_add_avx2, ln_add_avx512, sc, w, b, xc);
    },
  );
}

/// Accumulates `F.adaptive_avg_pool1d(src, dst_len)` into `dst` (both `[len, c]`).
fn adaptive_avg_pool1d_add(src: &[f32], src_len: usize, c: usize, dst: &mut [f32], dst_len: usize) {
  if src_len == 0 || dst_len == 0 {
    return;
  }
  for o in 0..dst_len {
    let start = (o * src_len) / dst_len;
    let end = ((o + 1) * src_len).div_ceil(dst_len).min(src_len);
    let count = end - start;
    if count == 0 {
      continue;
    }
    let inv = 1.0 / count as f32;
    let dst_row = &mut dst[o * c..][..c];
    for i in start..end {
      let src_row = &src[i * c..][..c];
      for (dv, &sv) in dst_row.iter_mut().zip(src_row) {
        *dv = ops::fma(sv, inv, *dv);
      }
    }
  }
}

#[inline]
fn nearest_index(dst_i: usize, dst_len: usize, src_len: usize) -> usize {
  if src_len <= 1 || dst_len == 0 {
    return 0;
  }
  ((dst_i * src_len) / dst_len).min(src_len - 1)
}

/// Parallel blocked transpose `[d0, d1, c] -> [d1, d0, c]` with 16×16 cache blocking.
pub(super) fn transpose_btd_par(src: &[f32], d0: usize, d1: usize, c: usize, dst: &mut [f32]) {
  const BLK: usize = 16;
  par_each(
    dst.chunks_mut(BLK * d0 * c).enumerate(),
    || (),
    |_, (jb, dst_blk)| {
      let j0 = jb * BLK;
      let j_len = BLK.min(d1 - j0);
      let mut i0 = 0usize;
      while i0 < d0 {
        let i_len = BLK.min(d0 - i0);
        for j_off in 0..j_len {
          let j = j0 + j_off;
          let d_row_base = j_off * d0 * c;
          for i_off in 0..i_len {
            let i = i0 + i_off;
            let s = &src[(i * d1 + j) * c..][..c];
            let d = &mut dst_blk[d_row_base + i * c..][..c];
            d.copy_from_slice(s);
          }
        }
        i0 += i_len;
      }
    },
  );
}

#[cfg(test)]
mod tests {
  use super::*;

  fn dummy_packed(k: usize, n: usize, fill: f32) -> PackedLinear {
    PackedLinear::from_row_major(&vec![fill; n * k], k, n, vec![0.0; n])
  }

  fn dummy_dw(c: usize, k: usize, w_val: f32) -> DwConvNorm {
    DwConvNorm {
      conv: DwConv1d {
        channels: c,
        kernel: k,
        stride: 1,
        pad: k / 2,
        weight: vec![w_val; c * k],
        bias: vec![0.0; c],
        has_bias: false,
      },
      norm: GlobLn { weight: vec![1.0; c], bias: vec![0.0; c] },
    }
  }

  fn dummy_ims(c: usize, k: usize, w_val: f32) -> InjectionMultiSum {
    InjectionMultiSum {
      local: dummy_dw(c, k, w_val),
      gate: dummy_dw(c, k, w_val),
      val: dummy_dw(c, k, w_val),
    }
  }

  #[test]
  fn uconv_last_layer_uses_fused_i_minus_1_quirk() {
    let c = 4;
    let depth = 5;
    let block = UConvBlock {
      dim: c,
      hidden: c,
      depth,
      proj_in: dummy_packed(c, c, 0.1),
      in_norm: GlobLn { weight: vec![1.0; c], bias: vec![0.0; c] },
      in_prelu: 0.25,
      spp: (0..depth).map(|_| dummy_dw(c, 5, 0.2)).collect(),
      globalatt: GlobalAttMlp {
        fc1: dummy_packed(c, c, 0.1),
        fc1_norm: GlobLn { weight: vec![1.0; c], bias: vec![0.0; c] },
        dw: DwConv1d {
          channels: c,
          kernel: 5,
          stride: 1,
          pad: 2,
          weight: vec![0.1; c * 5],
          bias: vec![0.0; c],
          has_bias: true,
        },
        fc2: dummy_packed(c, c, 0.1),
        fc2_norm: GlobLn { weight: vec![1.0; c], bias: vec![0.0; c] },
      },
      fuse: (0..depth).map(|_| dummy_ims(c, 1, 0.5)).collect(),
      last: (0..depth - 1).map(|_| dummy_ims(c, 5, 0.7)).collect(),
      proj_out: dummy_packed(c, c, 0.1),
    };

    let base_fused: Vec<(Vec<f32>, usize)> = (0..depth)
      .map(|i| {
        let len = (16usize >> i).max(1);
        let data: Vec<f32> = (0..len * c).map(|k| (i * 10 + k) as f32 * 0.05 - 0.3).collect();
        (data, len)
      })
      .collect();

    let ref_out = block.decode_last_layers(&base_fused);

    // Perturbing fused[4] MUST have zero effect because i = 3 reads fused[2].
    let mut perturb_4 = base_fused.clone();
    for (k, v) in perturb_4[4].0.iter_mut().enumerate() {
      *v += if k % 2 == 0 { 123.0 } else { -77.0 };
    }
    let out_p4 = block.decode_last_layers(&perturb_4);
    assert_eq!(ref_out, out_p4, "fused[4] must be ignored due to fused[i-1] quirk");

    // Perturbing fused[2] with a non-uniform signal (since GlobLN is shift-invariant) MUST change
    // the output.
    let mut perturb_2 = base_fused;
    for (k, v) in perturb_2[2].0.iter_mut().enumerate() {
      *v += if k % 2 == 0 { 5.0 } else { -5.0 };
    }
    let out_p2 = block.decode_last_layers(&perturb_2);
    let diff = ref_out.iter().zip(&out_p2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff > 1e-4, "fused[2] perturbation must change last_layer output (diff={diff})");
  }
}
