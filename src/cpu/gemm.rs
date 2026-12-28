// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! Matrix products of the encoders on the CPU: `c = epilogue(a·Wᵀ + b)` with W kept in its GGUF
//! type. W is unpacked 16 rows at a time into f32 panels `[k][16]`, and a tile of 6 rows × 16
//! columns of fused multiply-adds (AVX2+FMA, NEON, else portable) runs over the rows of `a`. A job
//! unpacks a group of panels that fits the L2 cache once and runs them over a range of rows,
//! 6 rows of `a` at a time while they are in L1; threads take jobs as they come free. W and `a`
//! are rounded to f16 first, as the GPU's GEMM rounds them (a near-tie of ivrit he-long falls on
//! the other side otherwise); products of halves are exact in f32.
//!
//! With AVX-VNNI or AVX512-VNNI, Q8_0 weights meet the rows of `a` rounded per 32 values to i16
//! instead: products summed exactly in i32, then scaled. On an N100 that is 7–10% faster than f32
//! FMA, on a Zen 4 on two cores 24–28%; the fixtures hold. (i8 rows, twice as fast again, change a
//! comma or a space now and then.)

use std::cell::RefCell;

use half::f16;
use half::slice::HalfFloatSliceExt;

use super::{Q8, dot, dot_f32_f16, ops, par_range};
use crate::error::{Result, bail};
use crate::gguf::{Tensor, Type};
use crate::gpu::Epilogue;

#[cfg(target_arch = "x86_64")]
thread_local! {
  static GEMM_A_SCRATCH: RefCell<(Vec<i16>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
  static GEMM_B_SCRATCH: RefCell<(Vec<i16>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

#[cfg(target_arch = "aarch64")]
thread_local! {
  static GEMM_DOT_A_SCRATCH: RefCell<(Vec<i8>, Vec<i8>, Vec<f32>)> =
    const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
  static GEMM_DOT_B_SCRATCH: RefCell<(Vec<i8>, Vec<f32>)> =
    const { RefCell::new((Vec::new(), Vec::new())) };
  static GEMM_F16_A_SCRATCH: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
  static GEMM_F16_B_SCRATCH: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
}

thread_local! {
  static GEMM_F32_A_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
  static GEMM_F32_B_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Panel width: output columns per tile.
pub const NR: usize = 16;
/// Rows of `a` per tile.
pub const MR: usize = 6;
/// Bytes of the panels a job unpacks.
const GROUP: usize = 384 << 10;

#[cfg(target_arch = "x86_64")]
struct Q8Packed {
  /// `[panels][k / 2][NR][2]` signed i8 weights, zero-padded past row `n`.
  q: Vec<i8>,
  /// `[panels][k / 32][NR]` f32 block scales, zero-padded past row `n`.
  d: Vec<f32>,
}

#[cfg(target_arch = "x86_64")]
struct F16Vnni {
  /// `[panels][k / 2][NR][2]` signed i16 weights in `[-8191, 8191]`, zero-padded past row `n`.
  q: Vec<i16>,
  /// `[panels][k / 32][NR]` f32 block scales, zero-padded past row `n`.
  d: Vec<f32>,
}

enum Weights {
  Q8(Q8),
  #[cfg(target_arch = "x86_64")]
  Q8Packed(Q8Packed),
  F16(Vec<f16>),
  #[cfg(target_arch = "x86_64")]
  F16Vnni(F16Vnni),
  F32(Vec<f32>),
}

/// A linear layer `y = x·Wᵀ + b`, W `[n][k]` in its GGUF type (Q8_0, F16 or F32).
pub struct Linear {
  pub n: usize,
  pub k: usize,
  w: Weights,
  /// `n` values, zeros without a bias.
  bias: Vec<f32>,
  has_bias: bool,
}

impl Linear {
  /// The weights `ws` (ggml dims `[k, …, rows]`) stacked along the output, and their biases (empty
  /// for none).
  pub fn new(ws: &[Tensor], bias: Vec<f32>) -> Result<Self> {
    Self::build(ws, bias, false)
  }

  /// Like [`Self::new`], for GEMM-only layers (encoders): on x86_64 CPUs with VNNI, prepacks
  /// `Q8_0` weights once into `[panel][k / 2][NR][2]` `i8` panels so `gemm` skips per-call
  /// weight packing without increasing steady-state RAM.
  pub fn for_gemm(ws: &[Tensor], bias: Vec<f32>) -> Result<Self> {
    Self::build(ws, bias, true)
  }

  fn build(ws: &[Tensor], bias: Vec<f32>, prepack: bool) -> Result<Self> {
    let k = ws[0].len() / ws[0].dims.last().unwrap();
    let n = ws.iter().map(|w| w.dims.last().unwrap()).sum::<usize>();
    if ws.iter().any(|w| w.ty != ws[0].ty || w.len() / w.dims.last().unwrap() != k) {
      bail!("stacked weights differ in type or shape");
    }

    // A header alone (`Hub::inspect`, `crate::check`) has no data to hold: the shape and type
    // checks above and the bias check below are all there is to validate, so skip the weights.
    let any_data = ws.iter().any(super::super::gguf::Tensor::has_data);
    let w = match ws[0].ty {
      Type::Q8_0 => {
        #[cfg(target_arch = "x86_64")]
        if prepack && any_data && super::x86::vnni().is_some() {
          Weights::Q8Packed(x86::stream_q8_i8_packed(ws, n, k)?)
        } else {
          let q8 = Q8::new(&ws.iter().collect::<Vec<_>>())?;
          if q8.k != k {
            bail!("linear layer: Q8_0 rows are {} wide, not {k}", q8.k);
          }
          Weights::Q8(q8)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
          let _ = prepack;
          let q8 = Q8::new(&ws.iter().collect::<Vec<_>>())?;
          if q8.k != k {
            bail!("linear layer: Q8_0 rows are {} wide, not {k}", q8.k);
          }
          Weights::Q8(q8)
        }
      }
      Type::F16 => {
        #[cfg(target_arch = "x86_64")]
        if prepack
          && any_data
          && k.is_multiple_of(32)
          && super::x86::vnni().is_some()
          && let Some(packed) = x86::stream_f16_vnni(ws, n, k)?
        {
          Weights::F16Vnni(packed)
        } else {
          let mut w = if any_data { Vec::with_capacity(n * k) } else { Vec::new() };
          for t in ws {
            t.read(2 << 20, |_, piece| {
              w.extend(piece.as_chunks::<2>().0.iter().map(|b| f16::from_le_bytes(*b)));
            })?;
          }
          Weights::F16(w)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
          let mut w = if any_data { Vec::with_capacity(n * k) } else { Vec::new() };
          for t in ws {
            t.read(2 << 20, |_, piece| {
              w.extend(piece.as_chunks::<2>().0.iter().map(|b| f16::from_le_bytes(*b)));
            })?;
          }
          Weights::F16(w)
        }
      }
      _ => {
        let w = if any_data {
          ws.iter().map(super::super::gguf::Tensor::to_f32).collect::<Result<Vec<_>>>()?.concat()
        } else {
          Vec::new()
        };
        Weights::F32(w)
      }
    };
    if !bias.is_empty() && bias.len() != n {
      bail!("linear layer {k}→{n}: bias has {} values", bias.len());
    }

    let has_bias = !bias.is_empty();
    let bias = if has_bias { bias } else { vec![0.0; n] };
    Ok(Self { n, k, w, bias, has_bias })
  }

  /// Row `r` of W in f32.
  pub fn row(&self, r: usize) -> Vec<f32> {
    let mut out = vec![0.0; self.k];
    self.row_into(r, &mut out);
    out
  }

  /// Writes row `r` of W in f32 into `out[..self.k]`.
  pub fn row_into(&self, r: usize, out: &mut [f32]) {
    let k = self.k;
    let out = &mut out[..k];
    match &self.w {
      Weights::Q8(q8) => q8.row_into(r, out),
      #[cfg(target_arch = "x86_64")]
      Weights::Q8Packed(p) => p.row_into(k, r, out),
      Weights::F16(w) => super::f16_to_f32(&w[r * k..][..k], out),
      #[cfg(target_arch = "x86_64")]
      Weights::F16Vnni(p) => p.row_into(k, r, out),
      Weights::F32(w) => out.copy_from_slice(&w[r * k..][..k]),
    }
  }

  /// Panel `p` into `out` `[k][NR]`: rows 16p.. of W, zeros past the last; `wide` is scratch of
  /// `k` floats.
  fn pack(&self, p: usize, out: &mut [f32], wide: &mut [f32]) {
    let k = self.k;
    #[cfg(target_arch = "x86_64")]
    if super::x86::avx2() {
      match &self.w {
        Weights::Q8(q8) if NR * p + NR <= self.n => {
          if super::x86::avx2_f16c() {
            // SAFETY: full 16-row panel is in bounds and CPU has AVX2+FMA+F16C.
            return unsafe { x86::pack_q8_f32_f16c(q8, NR * p, out) };
          }
          // SAFETY: full 16-row panel is in bounds and CPU has AVX2+FMA.
          return unsafe { x86::pack_q8_f32_avx2(q8, NR * p, out) };
        }
        Weights::Q8Packed(packed) => {
          // SAFETY: panel `p` is in bounds (zero-padded past `n`) and CPU has AVX2+FMA.
          return unsafe { x86::pack_q8_packed_f32_avx2(packed, k, p, out) };
        }
        Weights::F16(w)
          if NR * p + NR <= self.n && k.is_multiple_of(8) && super::x86::avx2_f16c() =>
        {
          // SAFETY: full 16-row panel is in bounds, `k` is a multiple of 8, and CPU has AVX2+F16C.
          return unsafe { x86::pack_f16_f32_avx2(w, k, NR * p, out) };
        }
        _ => {}
      }
    }
    for j in 0..NR {
      let row = NR * p + j;
      if row >= self.n {
        out.iter_mut().skip(j).step_by(NR).for_each(|v| *v = 0.0);
        continue;
      }

      match &self.w {
        Weights::Q8(q8) => {
          let (q, d) = (&q8.q[row * k..][..k], &q8.d[row * k / 32..][..k / 32]);
          for ((q, d), out) in
            q.as_chunks::<32>().0.iter().zip(d).zip(out.as_chunks_mut::<{ 32 * NR }>().0)
          {
            for (q, out) in q.iter().zip(out.as_chunks_mut::<NR>().0) {
              out[j] = to_half(*q as f32 * d);
            }
          }
        }
        #[cfg(target_arch = "x86_64")]
        Weights::Q8Packed(packed) => {
          let blocks = k / 32;
          let pq = &packed.q[p * k * NR..][..k * NR];
          let pd = &packed.d[p * blocks * NR..][..blocks * NR];
          for ((q_blk, &d), out_blk) in pq
            .as_chunks::<{ 32 * NR }>()
            .0
            .iter()
            .zip(pd.iter().skip(j).step_by(NR))
            .zip(out.as_chunks_mut::<{ 32 * NR }>().0)
          {
            for (q_pair, out_pair) in
              q_blk.as_chunks::<{ 2 * NR }>().0.iter().zip(out_blk.as_chunks_mut::<{ 2 * NR }>().0)
            {
              out_pair[j] = to_half(q_pair[2 * j] as f32 * d);
              out_pair[NR + j] = to_half(q_pair[2 * j + 1] as f32 * d);
            }
          }
        }
        Weights::F16(w) => {
          let wide = &mut wide[..k];
          w[row * k..][..k].convert_to_f32_slice(wide);
          for (w, out) in wide.iter().zip(out.as_chunks_mut::<NR>().0) {
            out[j] = *w;
          }
        }
        #[cfg(target_arch = "x86_64")]
        Weights::F16Vnni(packed) => {
          let blocks = k / 32;
          let pq = &packed.q[p * k * NR..][..k * NR];
          let pd = &packed.d[p * blocks * NR..][..blocks * NR];
          for ((q_blk, &d), out_blk) in pq
            .as_chunks::<{ 32 * NR }>()
            .0
            .iter()
            .zip(pd.iter().skip(j).step_by(NR))
            .zip(out.as_chunks_mut::<{ 32 * NR }>().0)
          {
            for (q_pair, out_pair) in
              q_blk.as_chunks::<{ 2 * NR }>().0.iter().zip(out_blk.as_chunks_mut::<{ 2 * NR }>().0)
            {
              out_pair[j] = to_half(q_pair[2 * j] as f32 * d);
              out_pair[NR + j] = to_half(q_pair[2 * j + 1] as f32 * d);
            }
          }
        }
        Weights::F32(w) => {
          for (w, out) in w[row * k..][..k].iter().zip(out.as_chunks_mut::<NR>().0) {
            out[j] = to_half(*w);
          }
        }
      }
    }
  }
}

/// Whether Q8_0 weights may use per-32 i16 activation quantization (VNNI / NEON `dotprod`).
///
/// Transformer `fc2` down-projections (`k > 2n` into `Residual(1.0)`) follow GELU with large
/// activation outliers, where per-32 i16 quantization pushes `ivrit he-long` across its
/// near-tie; leave them to the f16-rounded f32 tile while keeping Conformer `Residual(0.5)`
/// down-projections on the fast integer path.
fn allows_i16_q8(k: usize, n: usize, epilogue: Epilogue) -> bool {
  !(k > 2 * n && matches!(epilogue, Epilogue::Residual(alpha) if alpha > 0.5))
}

/// Activation normalization fused into [`gemm_norm`]'s row-preparation pass.
#[derive(Clone, Copy)]
pub enum Norm<'a> {
  Layer { w: &'a [f32], b: &'a [f32], eps: f32 },
  Rms { w: &'a [f32], eps: f32 },
}

impl Norm<'_> {
  #[inline]
  fn check(&self, k: usize) {
    match *self {
      Self::Layer { w, b, .. } => {
        assert_eq!(w.len(), k, "gemm_norm: layer norm weight has {} values, expected {k}", w.len());
        assert_eq!(b.len(), k, "gemm_norm: layer norm bias has {} values, expected {k}", b.len());
      }
      Self::Rms { w, .. } => {
        assert_eq!(w.len(), k, "gemm_norm: rms norm weight has {} values, expected {k}", w.len());
      }
    }
  }

  #[inline]
  fn apply_row(&self, x: &[f32], y: &mut [f32]) {
    match *self {
      Self::Layer { w, b, eps } => ops::layer_norm_rows(x, w, b, y, eps),
      Self::Rms { w, eps } => ops::rms_norm_rows(x, w, y, eps),
    }
  }
}

/// Runs `f(row, row_slice)` for every row in `0..m`, split into `~4 * threads` contiguous chunks.
/// When `norm` is `Some`, each worker normalizes row `row` of `a` into its own L1-hot `Vec<f32>`
/// scratch buffer before calling `f`.
fn par_prep_rows(
  a: &[f32],
  k: usize,
  m: usize,
  norm: Option<Norm<'_>>,
  f: impl Fn(usize, &[f32]) + Sync,
) {
  let rows = m.div_ceil(4 * super::threads()).max(1);
  let chunks = m.div_ceil(rows);
  match norm {
    Some(norm) => par_range(
      chunks,
      || vec![0.0f32; k],
      |tmp, ci| {
        let r0 = ci * rows;
        for row in r0..(r0 + rows).min(m) {
          norm.apply_row(&a[row * k..][..k], tmp);
          f(row, tmp);
        }
      },
    ),
    None => par_range(
      chunks,
      || (),
      |_, ci| {
        let r0 = ci * rows;
        for row in r0..(r0 + rows).min(m) {
          f(row, &a[row * k..][..k]);
        }
      },
    ),
  }
}

/// `c = epilogue(a·Wᵀ + b)` for `m` rows of `a` `[m][k]` into `c` `[m][n]`.
pub fn gemm(a: &[f32], l: &Linear, c: &mut [f32], m: usize, epilogue: Epilogue) {
  gemm_inner(a, None, l, c, m, epilogue);
}

/// `c = epilogue(norm(x)·Wᵀ + b)` for `m` rows of `x` `[m][k]` into `c` `[m][n]`, fusing row
/// normalization directly into each worker's activation preparation pass.
pub fn gemm_norm(
  x: &[f32],
  norm: Norm<'_>,
  l: &Linear,
  c: &mut [f32],
  m: usize,
  epilogue: Epilogue,
) {
  gemm_inner(x, Some(norm), l, c, m, epilogue);
}

fn gemm_inner(
  a: &[f32],
  norm: Option<Norm<'_>>,
  l: &Linear,
  c: &mut [f32],
  m: usize,
  epilogue: Epilogue,
) {
  let k = l.k;
  let out = m.checked_mul(l.n).expect("gemm: m * n overflows usize");
  assert!(c.len() >= out, "gemm: c has {} values, needs {out}", c.len());
  // No rows, columns or summed dimension: nothing to compute (and no `Out` to write).
  if m == 0 || k == 0 || l.n == 0 {
    return;
  }
  if let Some(norm) = &norm {
    norm.check(k);
  }
  #[cfg(target_arch = "x86_64")]
  let vnni_plan = match &l.w {
    Weights::Q8(q8) if allows_i16_q8(k, l.n, epilogue) => Some((VnniWeights::RowMajor(q8), false)),
    Weights::Q8Packed(p) if allows_i16_q8(k, l.n, epilogue) => {
      Some((VnniWeights::Packed(p), false))
    }
    Weights::F16Vnni(p) => Some((VnniWeights::PackedI16(p), true)),
    _ => None,
  };
  #[cfg(target_arch = "x86_64")]
  if let Some((vw, q13)) = vnni_plan
    && let Some(vnni) = super::x86::vnni()
  {
    // Pad row stride by 1 cache line (32 i16 = 64 B) so power-of-2 `k` rows never alias L1d sets.
    let k_stride = k + 32;
    let d_stride = k / 32;
    let q_need = m * k_stride;
    let d_need = m * d_stride;
    return GEMM_A_SCRATCH.with(|cell| {
      let mut scratch = cell.borrow_mut();
      let (q, d) = &mut *scratch;
      super::ensure_len(q, q_need, 0);
      super::ensure_len(d, d_need, 0.0);
      let q_ptr = Out(q.as_mut_ptr());
      let d_ptr = Out(d.as_mut_ptr());
      par_prep_rows(a, k, m, norm, |row, row_a| {
        // SAFETY: disjoint row slices of `q` and `d`, and `vnni().is_some()` implies AVX2+FMA.
        unsafe {
          let qs = q_ptr.slice_mut(row * k_stride, k);
          let ds = d_ptr.slice_mut(row * d_stride, d_stride);
          if q13 {
            x86::quantize_scaled(row_a, qs, ds, x86::Q13_MAX);
          } else {
            x86::quantize(row_a, qs, ds);
          }
        }
      });
      let (aq, ad) = (&q[..q_need], &d[..d_need]);
      let (kq, kd) = (k * NR, d_stride * NR);
      jobs_vnni(l, vw, c, VnniArgs { aq, ad, k_stride, m, epilogue, kq, kd, vnni });
    });
  }
  #[cfg(target_arch = "aarch64")]
  if let Weights::Q8(q8) = &l.w
    && neon::dotprod()
    && allows_i16_q8(k, l.n, epilogue)
  {
    // Pad row stride by 1 cache line (64 B) so power-of-2 `k` rows never alias L1d sets.
    let k_stride = k + 64;
    let d_stride = k / 32;
    let q_need = m * k_stride;
    let d_need = m * d_stride;
    return GEMM_DOT_A_SCRATCH.with(|cell| {
      let mut scratch = cell.borrow_mut();
      let (ah, al, ad) = &mut *scratch;
      super::ensure_len(ah, q_need, 0);
      super::ensure_len(al, q_need, 0);
      super::ensure_len(ad, d_need, 0.0);
      let ah_ptr = Out(ah.as_mut_ptr());
      let al_ptr = Out(al.as_mut_ptr());
      let ad_ptr = Out(ad.as_mut_ptr());
      par_prep_rows(a, k, m, norm, |row, row_a| {
        // SAFETY: disjoint row slices of `ah`, `al`, and `ad`, and `dotprod` was checked.
        unsafe {
          let hs = ah_ptr.slice_mut(row * k_stride, k);
          let ls = al_ptr.slice_mut(row * k_stride, k);
          let ds = ad_ptr.slice_mut(row * d_stride, d_stride);
          neon::quantize_i16(row_a, hs, ls, ds);
        }
      });
      jobs_dotprod(
        l,
        q8,
        c,
        DotAct { ah: &ah[..q_need], al: &al[..q_need], ad: &ad[..d_need], k_stride, m, epilogue },
      );
    });
  }
  #[cfg(target_arch = "aarch64")]
  if let Weights::F16(w) = &l.w
    && k.is_multiple_of(32)
    && neon::fp16()
  {
    let k_stride = k + 32;
    let a_need = m * k_stride;
    let overflow = std::sync::atomic::AtomicBool::new(false);
    let ran = GEMM_F16_A_SCRATCH.with(|cell| {
      let mut a_buf = cell.borrow_mut();
      super::ensure_len(&mut a_buf, a_need, 0);
      let a_ptr = Out(a_buf.as_mut_ptr());
      par_prep_rows(a, k, m, norm, |row, row_a| {
        // SAFETY: disjoint row slices of `a_buf` and CPU has `fp16`.
        let dst = unsafe { a_ptr.slice_mut(row * k_stride, k) };
        if !unsafe { neon::f32_to_f16_checked(row_a, dst) } {
          overflow.store(true, std::sync::atomic::Ordering::Relaxed);
        }
      });
      if overflow.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
      }
      jobs_f16_neon(l, w, c, &a_buf[..a_need], k_stride, m, epilogue);
      true
    });
    if ran {
      return;
    }
  }
  // Non-VNNI path (Zen 3 / Apple Silicon / portable): parallel f16 rounding with L1d-alias-free
  // row padding and reusable thread-local scratch.
  let k_stride = k + 16;
  let a_need = m * k_stride;
  let kb = k * NR;
  GEMM_F32_A_SCRATCH.with(|cell| {
    let mut a_buf = cell.borrow_mut();
    super::ensure_len(&mut a_buf, a_need, 0.0);
    let a_ptr = Out(a_buf.as_mut_ptr());
    par_prep_rows(a, k, m, norm, |row, row_a| {
      // SAFETY: disjoint row slices of `a_buf`.
      let dst = unsafe { a_ptr.slice_mut(row * k_stride, k) };
      to_half_slice(row_a, dst);
    });
    let a_ref = &a_buf[..a_need];
    jobs_f32(l, a_ref, k_stride, c, m, epilogue, kb);
  });
}

#[cfg(target_arch = "x86_64")]
impl Q8Packed {
  fn row_into(&self, k: usize, r: usize, out: &mut [f32]) {
    let panel = r / NR;
    let j = r % NR;
    let blocks = k / 32;
    let pq = &self.q[panel * k * NR..][..k * NR];
    let pd = &self.d[panel * blocks * NR..][..blocks * NR];
    for ((out_blk, q_blk), &d_blk) in out[..k]
      .as_chunks_mut::<32>()
      .0
      .iter_mut()
      .zip(pq.as_chunks::<{ 32 * NR }>().0)
      .zip(pd.iter().skip(j).step_by(NR))
    {
      for (out_pair, q_pair) in
        out_blk.as_chunks_mut::<2>().0.iter_mut().zip(q_blk.as_chunks::<{ 2 * NR }>().0)
      {
        out_pair[0] = q_pair[2 * j] as f32 * d_blk;
        out_pair[1] = q_pair[2 * j + 1] as f32 * d_blk;
      }
    }
  }

  fn rows(&self, k: usize, r0: usize, x: &[f32], out: &mut [f32]) {
    let mut row = vec![0.0; k];
    for (i, o) in out.iter_mut().enumerate() {
      self.row_into(k, r0 + i, &mut row);
      *o = dot(&row, &x[..k]);
    }
  }
}

#[cfg(target_arch = "x86_64")]
impl F16Vnni {
  fn row_into(&self, k: usize, r: usize, out: &mut [f32]) {
    let panel = r / NR;
    let j = r % NR;
    let blocks = k / 32;
    let pq = &self.q[panel * k * NR..][..k * NR];
    let pd = &self.d[panel * blocks * NR..][..blocks * NR];
    for ((out_blk, q_blk), &d_blk) in out[..k]
      .as_chunks_mut::<32>()
      .0
      .iter_mut()
      .zip(pq.as_chunks::<{ 32 * NR }>().0)
      .zip(pd.iter().skip(j).step_by(NR))
    {
      for (out_pair, q_pair) in
        out_blk.as_chunks_mut::<2>().0.iter_mut().zip(q_blk.as_chunks::<{ 2 * NR }>().0)
      {
        out_pair[0] = q_pair[2 * j] as f32 * d_blk;
        out_pair[1] = q_pair[2 * j + 1] as f32 * d_blk;
      }
    }
  }

  fn rows(&self, k: usize, r0: usize, x: &[f32], out: &mut [f32]) {
    let mut row = vec![0.0; k];
    for (i, o) in out.iter_mut().enumerate() {
      self.row_into(k, r0 + i, &mut row);
      *o = dot(&row, &x[..k]);
    }
  }
}

#[cfg(target_arch = "x86_64")]
enum GemvVnni<'a> {
  None,
  Avx512(&'a [i16], &'a [f32]),
  Avx2(&'a [i16], &'a [f32]),
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn gemv_q8_rows(q8: &Q8, r0: usize, x: &[f32], vnni: &GemvVnni<'_>, out: &mut [f32]) {
  match *vnni {
    GemvVnni::Avx512(xq, xd) => {
      // SAFETY: CPU has AVX512F + AVX512BW + AVX512VNNI.
      unsafe { super::x86::rows_vnni_avx512(q8, r0, xq, xd, out) };
    }
    GemvVnni::Avx2(xq, xd) => {
      // SAFETY: CPU has AVX2 + FMA + AVX-VNNI.
      unsafe { super::x86::rows_vnni_avx2(q8, r0, xq, xd, out) };
    }
    GemvVnni::None => q8.rows(r0, x, out),
  }
}

/// `c = epilogue(x·Wᵀ + b)` for one row `x` `[k]` into `c` `[n]`, in f32 (or i16 VNNI for Q8_0
/// weights, matching `gemm`): blocks of rows on pooled threads when there is enough work for them.
pub fn gemv(x: &[f32], l: &Linear, c: &mut [f32], epilogue: Epilogue) {
  let k = l.k;
  assert!(x.len() >= k && c.len() >= l.n);
  #[cfg(target_arch = "x86_64")]
  let (mut xq_stack, mut xd_stack) = ([0i16; 4096], [0.0f32; 128]);
  #[cfg(target_arch = "x86_64")]
  let (mut xq_heap, mut xd_heap) = (Vec::new(), Vec::new());
  #[cfg(target_arch = "x86_64")]
  let vnni = if let Weights::Q8(_) = &l.w {
    let kind = if super::x86::avx512_vnni_bw() {
      1u8
    } else if super::x86::vnni() == Some(super::x86::Vnni::Avx) {
      2u8
    } else {
      0u8
    };
    if kind != 0 {
      let (xq, xd): (&mut [i16], &mut [f32]) = if k <= 4096 {
        (&mut xq_stack[..k], &mut xd_stack[..k / 32])
      } else {
        xq_heap.resize(k, 0);
        xd_heap.resize(k / 32, 0.0);
        (&mut xq_heap, &mut xd_heap)
      };
      // SAFETY: CPU has AVX2+FMA.
      unsafe { x86::quantize(&x[..k], xq, xd) };
      if kind == 1 { GemvVnni::Avx512(xq, xd) } else { GemvVnni::Avx2(xq, xd) }
    } else {
      GemvVnni::None
    }
  } else {
    GemvVnni::None
  };
  // Dynamic work-stealing blocks (~4 per thread, at least 2^16 MACs each, multiple of 4 rows) so
  // fast cores (e.g. Apple Silicon P-cores) or unpreempted threads absorb work without tail waits.
  let rows = l.n.div_ceil(super::threads() * 4).max((1 << 16) / k).next_multiple_of(4);
  let chunks = l.n.div_ceil(rows);
  let c_ptr = Out(c.as_mut_ptr());
  par_range(
    chunks,
    || (),
    |_, i| {
      let r0 = i * rows;
      let len = (l.n - r0).min(rows);
      // SAFETY: chunk `i` owns disjoint slice `r0..r0 + len` of `c`.
      let c = unsafe { c_ptr.slice_mut(r0, len) };
      if !l.has_bias && matches!(epilogue, Epilogue::Bias) {
        match &l.w {
          Weights::Q8(q8) => {
            #[cfg(target_arch = "x86_64")]
            gemv_q8_rows(q8, r0, x, &vnni, c);
            #[cfg(not(target_arch = "x86_64"))]
            q8.rows(r0, x, c);
          }
          #[cfg(target_arch = "x86_64")]
          Weights::Q8Packed(p) => p.rows(k, r0, x, c),
          Weights::F16(w) => {
            for (o, w) in c.iter_mut().zip(w[r0 * k..].chunks_exact(k)) {
              *o = dot_f32_f16(x, w);
            }
          }
          #[cfg(target_arch = "x86_64")]
          Weights::F16Vnni(p) => p.rows(k, r0, x, c),
          Weights::F32(w) => {
            for (o, w) in c.iter_mut().zip(w[r0 * k..].chunks_exact(k)) {
              *o = dot(w, x);
            }
          }
        }
        return;
      }
      let mut acc = [0.0f32; 64];
      let mut off = 0;
      while off < len {
        let strip = (len - off).min(64);
        let acc = &mut acc[..strip];
        let row = r0 + off;
        match &l.w {
          Weights::Q8(q8) => {
            #[cfg(target_arch = "x86_64")]
            gemv_q8_rows(q8, row, x, &vnni, acc);
            #[cfg(not(target_arch = "x86_64"))]
            q8.rows(row, x, acc);
          }
          #[cfg(target_arch = "x86_64")]
          Weights::Q8Packed(p) => p.rows(k, row, x, acc),
          Weights::F16(w) => {
            for (a, w) in acc.iter_mut().zip(w[row * k..].chunks_exact(k)) {
              *a = dot_f32_f16(x, w);
            }
          }
          #[cfg(target_arch = "x86_64")]
          Weights::F16Vnni(p) => p.rows(k, row, x, acc),
          Weights::F32(w) => {
            for (a, w) in acc.iter_mut().zip(w[row * k..].chunks_exact(k)) {
              *a = dot(w, x);
            }
          }
        }
        if !l.has_bias && matches!(epilogue, Epilogue::Residual(1.0)) {
          for (c, &a) in c[off..off + strip].iter_mut().zip(&*acc) {
            *c += a;
          }
        } else {
          finish(&mut c[off..off + strip], acc, &l.bias[row..], epilogue);
        }
        off += strip;
      }
    },
  );
}

/// `argmax_i (x · W[i] + b[i])`, breaking ties to the lowest index, without materializing the full
/// output vector.
pub fn gemv_argmax(x: &[f32], l: &Linear) -> u32 {
  let k = l.k;
  assert!(x.len() >= k);
  #[cfg(target_arch = "x86_64")]
  let (mut xq_stack, mut xd_stack) = ([0i16; 4096], [0.0f32; 128]);
  #[cfg(target_arch = "x86_64")]
  let (mut xq_heap, mut xd_heap) = (Vec::new(), Vec::new());
  #[cfg(target_arch = "x86_64")]
  let vnni = if let Weights::Q8(_) = &l.w {
    let kind = if super::x86::avx512_vnni_bw() {
      1u8
    } else if super::x86::vnni() == Some(super::x86::Vnni::Avx) {
      2u8
    } else {
      0u8
    };
    if kind != 0 {
      let (xq, xd): (&mut [i16], &mut [f32]) = if k <= 4096 {
        (&mut xq_stack[..k], &mut xd_stack[..k / 32])
      } else {
        xq_heap.resize(k, 0);
        xd_heap.resize(k / 32, 0.0);
        (&mut xq_heap, &mut xd_heap)
      };
      // SAFETY: CPU has AVX2+FMA.
      unsafe { x86::quantize(&x[..k], xq, xd) };
      if kind == 1 { GemvVnni::Avx512(xq, xd) } else { GemvVnni::Avx2(xq, xd) }
    } else {
      GemvVnni::None
    }
  } else {
    GemvVnni::None
  };
  let rows = l.n.div_ceil(super::threads() * 4).max((1 << 16) / k).next_multiple_of(4);
  let chunks = l.n.div_ceil(rows);
  let mut partials = vec![(0usize, f32::NEG_INFINITY); chunks];
  let p_ptr = Out(partials.as_mut_ptr());
  par_range(
    chunks,
    || (),
    |_, i| {
      let r0 = i * rows;
      let len = (l.n - r0).min(rows);
      let mut best_idx = r0;
      let mut best_val = f32::NEG_INFINITY;
      let mut acc = [0.0f32; 64];
      let mut off = 0;
      while off < len {
        let strip = (len - off).min(64);
        let acc = &mut acc[..strip];
        let row = r0 + off;
        match &l.w {
          Weights::Q8(q8) => {
            #[cfg(target_arch = "x86_64")]
            gemv_q8_rows(q8, row, x, &vnni, acc);
            #[cfg(not(target_arch = "x86_64"))]
            q8.rows(row, x, acc);
          }
          #[cfg(target_arch = "x86_64")]
          Weights::Q8Packed(p) => p.rows(k, row, x, acc),
          Weights::F16(w) => {
            for (a, w) in acc.iter_mut().zip(w[row * k..].chunks_exact(k)) {
              *a = dot_f32_f16(x, w);
            }
          }
          #[cfg(target_arch = "x86_64")]
          Weights::F16Vnni(p) => p.rows(k, row, x, acc),
          Weights::F32(w) => {
            for (a, w) in acc.iter_mut().zip(w[row * k..].chunks_exact(k)) {
              *a = dot(w, x);
            }
          }
        }
        if l.has_bias {
          for (j, (&a, &b)) in acc.iter().zip(&l.bias[row..]).enumerate() {
            let v = a + b;
            if v > best_val {
              best_val = v;
              best_idx = row + j;
            }
          }
        } else {
          for (j, &v) in acc.iter().enumerate() {
            if v > best_val {
              best_val = v;
              best_idx = row + j;
            }
          }
        }
        off += strip;
      }
      // SAFETY: chunk `i` owns slot `i` of `partials`.
      unsafe { *p_ptr.ptr().add(i) = (best_idx, best_val) };
    },
  );
  let (mut best_idx, mut best_val) = (0usize, f32::NEG_INFINITY);
  for &(idx, val) in &partials {
    if val > best_val {
      best_val = val;
      best_idx = idx;
    }
  }
  best_idx as u32
}

/// `x` rounded to the nearest f16 (ties to even), as the GPU's `to_half`: subnormal halves are
/// multiples of 2⁻²⁴, and values past the f16 range keep their exponent rather than become inf.
#[inline(always)]
fn to_half(x: f32) -> f32 {
  let b = x.to_bits();
  let normal = f32::from_bits(b.wrapping_add(0xfff).wrapping_add((b >> 13) & 1) & 0xffff_e000);
  if x.abs() < f32::from_bits(0x3880_0000) {
    (x * 16_777_216.0).round_ties_even() / 16_777_216.0
  } else {
    normal
  }
}

fn to_half_slice(src: &[f32], dst: &mut [f32]) {
  #[cfg(target_arch = "x86_64")]
  if super::x86::avx2_f16c() {
    // SAFETY: CPU has AVX2, FMA, and F16C.
    return unsafe { to_half_slice_f16c(src, dst) };
  }
  #[cfg(target_arch = "x86_64")]
  if super::x86::avx2() {
    // SAFETY: CPU has AVX2 and FMA.
    return unsafe { to_half_slice_avx2(src, dst) };
  }
  for (d, &s) in dst.iter_mut().zip(src) {
    *d = to_half(s);
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
fn to_half_slice_f16c(src: &[f32], dst: &mut [f32]) {
  use std::arch::x86_64::*;
  let n = src.len().min(dst.len());
  let n8 = n / 8 * 8;
  let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
  let max_f16 = _mm256_set1_ps(65504.0);
  let sp = src.as_ptr();
  let dp = dst.as_mut_ptr();
  let mut i = 0;
  while i < n8 {
    // SAFETY: 8 f32 reads from `src` and 8 f32 writes to `dst` below `n8 <= n`.
    unsafe {
      let v = _mm256_loadu_ps(sp.add(i));
      let ok = _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_and_ps(v, abs_mask), max_f16);
      if _mm256_movemask_ps(ok) == 0xff {
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
        _mm256_storeu_ps(dp.add(i), _mm256_cvtph_ps(h));
      } else {
        for j in 0..8 {
          *dp.add(i + j) = to_half(*sp.add(i + j));
        }
      }
    }
    i += 8;
  }
  for j in n8..n {
    dst[j] = to_half(src[j]);
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn to_half_slice_avx2(src: &[f32], dst: &mut [f32]) {
  for (d, &s) in dst.iter_mut().zip(src) {
    *d = to_half(s);
  }
}

/// Panel-group and row-split schedule for one tiled GEMM pass.
struct TileGrid {
  panels: usize,
  per_group: usize,
  splits: usize,
  rows: usize,
  m: usize,
}

impl TileGrid {
  /// Groups panels up to `GROUP` bytes while targeting `4 * threads` jobs (x86 VNNI and the
  /// portable f32 tile).
  fn by_bytes(n: usize, m: usize, mr: usize, nr: usize, bytes: usize, even: bool) -> Self {
    let panels = n.div_ceil(nr);
    let target_groups = 4 * super::threads();
    let min_per = if even { 2 } else { 1 };
    let mut per_group = (GROUP / bytes).clamp(1, panels);
    if panels.div_ceil(per_group) < target_groups {
      per_group = (panels / target_groups).max(min_per).min(per_group);
    }
    if even && per_group > 2 {
      per_group &= !1;
    }
    Self::finish(panels, per_group, target_groups, m, mr)
  }

  /// Targets `8 * threads` jobs with smaller cache groups (NEON `dotprod` and `fp16` on
  /// heterogeneous big.LITTLE cores).
  #[cfg(target_arch = "aarch64")]
  fn by_budget(
    n: usize,
    m: usize,
    mr: usize,
    nr: usize,
    budget: usize,
    panel_elems: usize,
  ) -> Self {
    let panels = n.div_ceil(nr);
    let target_groups = 8 * super::threads();
    let per_group = (panels / target_groups).clamp(1, (budget / panel_elems).max(1));
    Self::finish(panels, per_group, target_groups, m, mr)
  }

  fn finish(panels: usize, per_group: usize, target_groups: usize, m: usize, mr: usize) -> Self {
    let groups = panels.div_ceil(per_group);
    let splits = target_groups.div_ceil(groups).min(m.div_ceil(8 * mr)).max(1);
    let rows = m.div_ceil(splits).next_multiple_of(mr);
    Self { panels, per_group, splits, rows, m }
  }

  fn run(&self, f: impl Fn(std::ops::Range<usize>, std::ops::Range<usize>) + Sync) {
    let jobs = self.panels.div_ceil(self.per_group) * self.splits;
    par_range(
      jobs,
      || (),
      |_, job| {
        let (g, s) = (job / self.splits, job % self.splits);
        let ps = g * self.per_group..((g + 1) * self.per_group).min(self.panels);
        let rows = s * self.rows..((s + 1) * self.rows).min(self.m);
        f(ps, rows);
      },
    );
  }
}

/// Slices `M` consecutive rows starting at `row` (clamping past `r1 - 1`) with stride `stride`
/// and active width `k`.
#[inline(always)]
fn clamped_rows<T, const M: usize>(
  src: &[T],
  stride: usize,
  k: usize,
  row: usize,
  r1: usize,
) -> [&[T]; M] {
  std::array::from_fn(|r| &src[(row + r).min(r1 - 1) * stride..][..k])
}

/// Writes one `MR × NR` accumulator tile into disjoint rows/columns of `c`.
///
/// # Safety
/// The `(rows, col0..col0 + NR)` rectangle (clamped to `n`) must lie inside `c` with stride `n`
/// and not alias any concurrent access.
unsafe fn finish_tile<const M: usize, const N: usize>(
  c: Out<f32>,
  acc: &[[f32; N]; M],
  rows: std::ops::Range<usize>,
  col0: usize,
  n: usize,
  bias: &[f32],
  epilogue: Epilogue,
) {
  let cols = col0..(col0 + N).min(n);
  let bias = &bias[cols.clone()];
  for (rr, acc_row) in rows.zip(acc) {
    // SAFETY: caller guarantees disjoint, in-bounds slices of `c`.
    let dst = unsafe { c.slice_mut(rr * n + cols.start, cols.len()) };
    finish(dst, &acc_row[..cols.len()], bias, epilogue);
  }
}

#[cfg(target_arch = "x86_64")]
struct VnniArgs<'a> {
  aq: &'a [i16],
  ad: &'a [f32],
  k_stride: usize,
  m: usize,
  epilogue: Epilogue,
  kq: usize,
  kd: usize,
  vnni: super::x86::Vnni,
}

#[cfg(target_arch = "x86_64")]
enum VnniWeights<'a> {
  RowMajor(&'a Q8),
  Packed(&'a Q8Packed),
  PackedI16(&'a F16Vnni),
}

#[cfg(target_arch = "x86_64")]
fn jobs_vnni(l: &Linear, weights: VnniWeights<'_>, c: &mut [f32], args: VnniArgs<'_>) {
  let VnniArgs { aq, ad, k_stride, m, epilogue, kq, kd, vnni } = args;
  let (n, k) = (l.n, l.k);
  let c = Out(c.as_mut_ptr());
  let d_stride = k / 32;
  match weights {
    VnniWeights::Packed(packed) => {
      let bytes = kq + 4 * kd;
      let use_avx512 = vnni == super::x86::Vnni::Avx512 && super::x86::avx512_vnni_bw();
      let grid = TileGrid::by_bytes(n, m, MR, NR, bytes, use_avx512);
      grid.run(|ps, rows| {
        let (r0, r1) = (rows.start, rows.end);
        for row in (r0..r1).step_by(MR) {
          let a = clamped_rows(aq, k_stride, k, row, r1);
          let ad_r = clamped_rows(ad, d_stride, d_stride, row, r1);
          let tile_rows = row..(row + MR).min(r1);
          let mut p = ps.start;
          if use_avx512 {
            while p + 1 < ps.end {
              let p1 = p + 1;
              // SAFETY: CPU has AVX512F + AVX512BW + AVX512VNNI + AVX512VL and panels are in bounds.
              let (acc0, acc1) = unsafe {
                x86::tile_i16_packed_avx512_x2(
                  a,
                  ad_r,
                  &packed.q[p * kq..][..kq],
                  &packed.d[p * kd..][..kd],
                  &packed.q[p1 * kq..][..kq],
                  &packed.d[p1 * kd..][..kd],
                  k,
                )
              };
              // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
              unsafe {
                finish_tile(c, &acc0, tile_rows.clone(), NR * p, n, &l.bias, epilogue);
                finish_tile(c, &acc1, tile_rows.clone(), NR * p1, n, &l.bias, epilogue);
              }
              p += 2;
            }
          }
          while p < ps.end {
            // SAFETY: the CPU has this VNNI (and AVX512BW when `use_avx512`).
            let acc = unsafe {
              if use_avx512 {
                x86::tile_i16_packed_avx512(
                  a,
                  ad_r,
                  &packed.q[p * kq..][..kq],
                  &packed.d[p * kd..][..kd],
                  k,
                )
              } else {
                match vnni {
                  super::x86::Vnni::Avx => x86::tile_i16_packed_avx(
                    a,
                    ad_r,
                    &packed.q[p * kq..][..kq],
                    &packed.d[p * kd..][..kd],
                    k,
                  ),
                  super::x86::Vnni::Avx512 => x86::tile_i16_packed_evex(
                    a,
                    ad_r,
                    &packed.q[p * kq..][..kq],
                    &packed.d[p * kd..][..kd],
                    k,
                  ),
                }
              }
            };
            // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
            unsafe {
              finish_tile(c, &acc, tile_rows.clone(), NR * p, n, &l.bias, epilogue);
            }
            p += 1;
          }
        }
      });
    }
    VnniWeights::PackedI16(packed) => {
      let bytes = 2 * kq + 4 * kd;
      let use_avx512 = vnni == super::x86::Vnni::Avx512 && super::x86::avx512f();
      let grid = TileGrid::by_bytes(n, m, MR, NR, bytes, use_avx512);
      grid.run(|ps, rows| {
        let (r0, r1) = (rows.start, rows.end);
        for row in (r0..r1).step_by(MR) {
          let a = clamped_rows(aq, k_stride, k, row, r1);
          let ad_r = clamped_rows(ad, d_stride, d_stride, row, r1);
          let tile_rows = row..(row + MR).min(r1);
          let mut p = ps.start;
          if use_avx512 {
            while p + 1 < ps.end {
              let p1 = p + 1;
              // SAFETY: CPU has AVX512F + AVX512VNNI + AVX512VL and panels are in bounds.
              let (acc0, acc1) = unsafe {
                x86::tile_i16_avx512_x2(
                  a,
                  ad_r,
                  &packed.q[p * kq..][..kq],
                  &packed.d[p * kd..][..kd],
                  &packed.q[p1 * kq..][..kq],
                  &packed.d[p1 * kd..][..kd],
                  k,
                )
              };
              // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
              unsafe {
                finish_tile(c, &acc0, tile_rows.clone(), NR * p, n, &l.bias, epilogue);
                finish_tile(c, &acc1, tile_rows.clone(), NR * p1, n, &l.bias, epilogue);
              }
              p += 2;
            }
          }
          while p < ps.end {
            // SAFETY: the CPU has this VNNI.
            let acc = unsafe {
              if use_avx512 {
                x86::tile_i16_avx512(
                  a,
                  ad_r,
                  &packed.q[p * kq..][..kq],
                  &packed.d[p * kd..][..kd],
                  k,
                )
              } else {
                match vnni {
                  super::x86::Vnni::Avx => {
                    x86::tile_i16(a, ad_r, &packed.q[p * kq..][..kq], &packed.d[p * kd..][..kd], k)
                  }
                  super::x86::Vnni::Avx512 => x86::tile_i16_evex(
                    a,
                    ad_r,
                    &packed.q[p * kq..][..kq],
                    &packed.d[p * kd..][..kd],
                    k,
                  ),
                }
              }
            };
            // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
            unsafe {
              finish_tile(c, &acc, tile_rows.clone(), NR * p, n, &l.bias, epilogue);
            }
            p += 1;
          }
        }
      });
    }
    VnniWeights::RowMajor(q8) => {
      let bytes = 2 * kq + 4 * kd;
      let use_avx512 = vnni == super::x86::Vnni::Avx512 && super::x86::avx512f();
      let grid = TileGrid::by_bytes(n, m, MR, NR, bytes, use_avx512);
      let pq_need = grid.per_group * kq;
      let pd_need = grid.per_group * kd;
      grid.run(|ps, rows| {
        GEMM_B_SCRATCH.with(|cell| {
          let mut scratch = cell.borrow_mut();
          let (pq, pd) = &mut *scratch;
          super::ensure_len(pq, pq_need, 0);
          super::ensure_len(pd, pd_need, 0.0);
          let count = ps.len();
          for (i, p) in ps.clone().enumerate() {
            x86::pack(q8, n, p, &mut pq[i * kq..][..kq], &mut pd[i * kd..][..kd]);
          }

          let (r0, r1) = (rows.start, rows.end);
          for row in (r0..r1).step_by(MR) {
            let a = clamped_rows(aq, k_stride, k, row, r1);
            let ad_r = clamped_rows(ad, d_stride, d_stride, row, r1);
            let tile_rows = row..(row + MR).min(r1);
            let mut i = 0;
            if use_avx512 {
              while i + 1 < count {
                let p0 = ps.start + i;
                let p1 = p0 + 1;
                // SAFETY: CPU has AVX512F + AVX512VNNI + AVX512VL.
                let (acc0, acc1) = unsafe {
                  x86::tile_i16_avx512_x2(
                    a,
                    ad_r,
                    &pq[i * kq..][..kq],
                    &pd[i * kd..][..kd],
                    &pq[(i + 1) * kq..][..kq],
                    &pd[(i + 1) * kd..][..kd],
                    k,
                  )
                };
                // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
                unsafe {
                  finish_tile(c, &acc0, tile_rows.clone(), NR * p0, n, &l.bias, epilogue);
                  finish_tile(c, &acc1, tile_rows.clone(), NR * p1, n, &l.bias, epilogue);
                }
                i += 2;
              }
            }
            while i < count {
              let p = ps.start + i;
              // SAFETY: the CPU has this VNNI.
              let acc = unsafe {
                if use_avx512 {
                  x86::tile_i16_avx512(a, ad_r, &pq[i * kq..][..kq], &pd[i * kd..][..kd], k)
                } else {
                  match vnni {
                    super::x86::Vnni::Avx => {
                      x86::tile_i16(a, ad_r, &pq[i * kq..][..kq], &pd[i * kd..][..kd], k)
                    }
                    super::x86::Vnni::Avx512 => {
                      x86::tile_i16_evex(a, ad_r, &pq[i * kq..][..kq], &pd[i * kd..][..kd], k)
                    }
                  }
                }
              };
              // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
              unsafe {
                finish_tile(c, &acc, tile_rows.clone(), NR * p, n, &l.bias, epilogue);
              }
              i += 1;
            }
          }
        });
      });
    }
  }
}

#[cfg(target_arch = "aarch64")]
struct DotAct<'a> {
  ah: &'a [i8],
  al: &'a [i8],
  ad: &'a [f32],
  k_stride: usize,
  m: usize,
  epilogue: Epilogue,
}

#[cfg(target_arch = "aarch64")]
fn jobs_dotprod(l: &Linear, q8: &Q8, c: &mut [f32], act: DotAct<'_>) {
  use neon::{DOT_MR, DOT_NR};
  // `DOT_NR = 16` halves `ah`/`al` reads across the shared DRAM bus (big win on Cortex-A55 at
  // `k = 4096`), and running full `k` in registers avoids `acc_buf` load/store overhead.
  let (n, k) = (l.n, l.k);
  let d_stride = k / 32;
  let kq = k * DOT_NR;
  let kd = d_stride * DOT_NR;
  let grid = TileGrid::by_budget(n, act.m, DOT_MR, DOT_NR, 65536, kq);
  let c = Out(c.as_mut_ptr());
  let pq_need = grid.per_group * kq;
  let pd_need = grid.per_group * kd;
  grid.run(|ps, rows| {
    GEMM_DOT_B_SCRATCH.with(|cell| {
      let mut scratch = cell.borrow_mut();
      let (pq, pd) = &mut *scratch;
      super::ensure_len(pq, pq_need, 0);
      super::ensure_len(pd, pd_need, 0.0);
      for (i, p) in ps.clone().enumerate() {
        neon::pack_q8_i8_16(q8, n, p, &mut pq[i * kq..][..kq], &mut pd[i * kd..][..kd]);
      }
      let (r0, r1) = (rows.start, rows.end);
      for row in (r0..r1).step_by(DOT_MR) {
        let ah_r = clamped_rows(act.ah, act.k_stride, k, row, r1);
        let al_r = clamped_rows(act.al, act.k_stride, k, row, r1);
        let ad_r = clamped_rows(act.ad, d_stride, d_stride, row, r1);
        let tile_rows = row..(row + DOT_MR).min(r1);
        for (i, p) in ps.clone().enumerate() {
          // SAFETY: CPU has `dotprod`, checked by caller.
          let acc = unsafe {
            neon::tile_i16_2x16(ah_r, al_r, ad_r, &pq[i * kq..][..kq], &pd[i * kd..][..kd], k)
          };
          // SAFETY: jobs write disjoint `(r0..r1, cols)` tiles of `c`.
          unsafe {
            finish_tile(c, &acc, tile_rows.clone(), DOT_NR * p, n, &l.bias, act.epilogue);
          }
        }
      }
    });
  });
}

#[cfg(target_arch = "aarch64")]
fn jobs_f16_neon(
  l: &Linear,
  w: &[f16],
  c: &mut [f32],
  a: &[u16],
  k_stride: usize,
  m: usize,
  epilogue: Epilogue,
) {
  use neon::{F16_MR, F16_NR};
  let (n, k) = (l.n, l.k);
  let kb = k * F16_NR;
  let grid = TileGrid::by_budget(n, m, F16_MR, F16_NR, 32768, kb);
  let c = Out(c.as_mut_ptr());
  let b_need = grid.per_group * kb;
  grid.run(|ps, rows| {
    GEMM_F16_B_SCRATCH.with(|cell| {
      let mut b = cell.borrow_mut();
      super::ensure_len(&mut b, b_need, 0);
      for (i, p) in ps.clone().enumerate() {
        neon::pack_f16_24(w, n, k, p, &mut b[i * kb..][..kb]);
      }
      let (r0, r1) = (rows.start, rows.end);
      for row in (r0..r1).step_by(F16_MR) {
        let a_r = clamped_rows(a, k_stride, k, row, r1);
        let tile_rows = row..(row + F16_MR).min(r1);
        for (i, p) in ps.clone().enumerate() {
          // SAFETY: CPU has `fp16`, checked by caller.
          let acc = unsafe { neon::tile_f16_6x24_f32(a_r, &b[i * kb..][..kb], k) };
          // SAFETY: jobs write disjoint `(r0..r1, cols)` tiles of `c`.
          unsafe {
            finish_tile(c, &acc, tile_rows.clone(), F16_NR * p, n, &l.bias, epilogue);
          }
        }
      }
    });
  });
}

fn jobs_f32(
  l: &Linear,
  a: &[f32],
  k_stride: usize,
  c: &mut [f32],
  m: usize,
  epilogue: Epilogue,
  kb: usize,
) {
  let (n, k) = (l.n, l.k);
  #[cfg(target_arch = "x86_64")]
  let use_avx512 = super::x86::avx512f();
  #[cfg(not(target_arch = "x86_64"))]
  let use_avx512 = false;
  let grid = TileGrid::by_bytes(n, m, MR, NR, 4 * kb, use_avx512);
  let c = Out(c.as_mut_ptr());
  let b_need = grid.per_group * kb;
  grid.run(|ps, rows| {
    GEMM_F32_B_SCRATCH.with(|cell| {
      let mut scratch = cell.borrow_mut();
      let (b, wide) = &mut *scratch;
      super::ensure_len(b, b_need, 0.0);
      super::ensure_len(wide, k, 0.0);
      let count = ps.len();
      for (i, p) in ps.clone().enumerate() {
        l.pack(p, &mut b[i * kb..][..kb], &mut wide[..k]);
      }

      let (r0, r1) = (rows.start, rows.end);
      for row in (r0..r1).step_by(MR) {
        let a_rows = clamped_rows(a, k_stride, k, row, r1);
        let tile_rows = row..(row + MR).min(r1);
        let mut i = 0;
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
          while i + 1 < count {
            let p0 = ps.start + i;
            let p1 = p0 + 1;
            // SAFETY: CPU has AVX-512F and both packed panels are in bounds.
            let (acc0, acc1) = unsafe {
              x86::tile_f32_avx512_x2(a_rows, &b[i * kb..][..kb], &b[(i + 1) * kb..][..kb], k)
            };
            // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
            unsafe {
              finish_tile(c, &acc0, tile_rows.clone(), NR * p0, n, &l.bias, epilogue);
              finish_tile(c, &acc1, tile_rows.clone(), NR * p1, n, &l.bias, epilogue);
            }
            i += 2;
          }
        }
        while i < count {
          let p = ps.start + i;
          #[cfg(target_arch = "x86_64")]
          let acc = if use_avx512 {
            // SAFETY: CPU has AVX-512F and packed panel is in bounds.
            unsafe { x86::tile_f32_avx512(a_rows, &b[i * kb..][..kb], k) }
          } else {
            tile(a_rows, &b[i * kb..][..kb], k)
          };
          #[cfg(not(target_arch = "x86_64"))]
          let acc = tile(a_rows, &b[i * kb..][..kb], k);
          // SAFETY: jobs write disjoint tiles of `c`, rows r0..r1 of their panels' columns.
          unsafe {
            finish_tile(c, &acc, tile_rows.clone(), NR * p, n, &l.bias, epilogue);
          }
          i += 1;
        }
      }
    });
  });
}

/// The panels `[k][NR]` of `b`, a matrix `[n][k]` (row stride `ld`) or with `transposed`
/// `[k][n]`, for `product`: zeros past n, and past the rows of `b` up to `k`.
pub fn panels(b: &[f32], ld: usize, n: usize, k: usize, rows: usize, transposed: bool) -> Vec<f32> {
  let num_panels = n.div_ceil(NR);
  let mut out = vec![0.0; num_panels * k * NR];
  panels_into(b, ld, n, k, rows, transposed, &mut out);
  out
}

fn pack_panel_scalar(
  b: &[f32],
  ld: usize,
  valid: usize,
  k: usize,
  rows: usize,
  row0: usize,
  out: &mut [f32],
) {
  for j in 0..valid {
    let src = &b[(row0 + j) * ld..][..rows];
    for (kk, out) in out.as_chunks_mut::<NR>().0.iter_mut().take(rows).enumerate() {
      out[j] = src[kk];
    }
  }
  if valid < NR {
    for out in out.as_chunks_mut::<NR>().0.iter_mut().take(rows) {
      out[valid..].fill(0.0);
    }
  }
  if rows < k {
    out[rows * NR..].fill(0.0);
  }
}

/// Writes `panels` into pre-allocated `out` (`n.div_ceil(NR) * k * NR` floats), zeroing only
/// padding past `n` and `rows`.
pub fn panels_into(
  b: &[f32],
  ld: usize,
  n: usize,
  k: usize,
  rows: usize,
  transposed: bool,
  out: &mut [f32],
) {
  let num_panels = n.div_ceil(NR);
  let out = &mut out[..num_panels * k * NR];
  if transposed {
    for kk in 0..rows {
      let src = &b[kk * ld..];
      for p in 0..num_panels {
        let col0 = p * NR;
        let len = NR.min(n - col0);
        let dst = &mut out[(p * k + kk) * NR..][..NR];
        dst[..len].copy_from_slice(&src[col0..col0 + len]);
        if len < NR {
          dst[len..].fill(0.0);
        }
      }
    }
    if rows < k {
      for p in 0..num_panels {
        out[(p * k + rows) * NR..(p + 1) * k * NR].fill(0.0);
      }
    }
    return;
  }
  for (p, out) in out.chunks_exact_mut(k * NR).enumerate() {
    let row0 = NR * p;
    let valid = NR.min(n - row0);
    #[cfg(target_arch = "x86_64")]
    if super::x86::avx2() && valid == NR && rows >= 4 && rows <= k {
      // SAFETY: CPU has AVX2, full 16-row panel (`valid == NR`), and `rows <= k`.
      unsafe { x86::panels_f32_avx2(b, ld, row0, k, rows, out) };
      continue;
    }
    pack_panel_scalar(b, ld, valid, k, rows, row0, out);
  }
}

/// Dimensions and leading strides for [`product_strided`].
#[derive(Clone, Copy)]
pub struct ProductStridedArgs {
  pub lda: usize,
  pub m: usize,
  /// Panel row stride in `b` (`>= k`).
  pub b_rows: usize,
  pub k: usize,
  pub ldc: usize,
}

/// Dimensions, leading strides, and epilogue for [`product_bias`].
#[derive(Clone, Copy)]
pub struct ProductBiasArgs {
  pub lda: usize,
  pub m: usize,
  pub n: usize,
  pub k: usize,
  pub ldc: usize,
  pub epilogue: Epilogue,
}

/// `c = a·b` for `m` rows of `a` (row stride `lda`, `k` long) and `b` as `panels`, on this
/// thread: all the panels' columns of `c` (row stride `ldc`, at least as wide).
pub fn product(a: &[f32], lda: usize, m: usize, b: &[f32], k: usize, c: &mut [f32], ldc: usize) {
  product_strided(a, b, c, ProductStridedArgs { lda, m, b_rows: k, k, ldc });
}

/// Like [`product`], where each panel in `b` has row stride `args.b_rows` (`>= args.k`), reading
/// only the first `args.k` rows of each panel.
pub fn product_strided(a: &[f32], b: &[f32], c: &mut [f32], args: ProductStridedArgs) {
  let ProductStridedArgs { lda, m, b_rows, k, ldc } = args;
  // No rows or no summed dimension: nothing to write (and `b_rows` may then be 0).
  if m == 0 || k == 0 {
    return;
  }
  let panels = b.len() / (b_rows * NR);
  let width = panels * NR;
  let need = (m - 1)
    .checked_mul(ldc)
    .and_then(|rows| rows.checked_add(width))
    .expect("product: the output size overflows usize");
  assert!(width <= ldc && c.len() >= need, "product: c has {} values, needs {need}", c.len());
  let stride = b_rows * NR;
  #[cfg(target_arch = "x86_64")]
  let use_avx512 = super::x86::avx512f();
  for i in (0..m).step_by(MR) {
    let a = clamped_rows(a, lda, k, i, m);
    let mut p = 0;
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
      while p + 1 < panels {
        // SAFETY: CPU has AVX-512F and both panels are in bounds.
        let (acc0, acc1) = unsafe {
          x86::tile_f32_avx512_x2(
            a,
            &b[p * stride..][..k * NR],
            &b[(p + 1) * stride..][..k * NR],
            k,
          )
        };
        store_tile(c, &acc0, i..(i + MR).min(m), NR * p..NR * p + NR, ldc, Epilogue::Bias);
        store_tile(
          c,
          &acc1,
          i..(i + MR).min(m),
          NR * (p + 1)..NR * (p + 1) + NR,
          ldc,
          Epilogue::Bias,
        );
        p += 2;
      }
    }
    while p < panels {
      #[cfg(target_arch = "x86_64")]
      let acc = if use_avx512 {
        // SAFETY: CPU has AVX-512F and panel is in bounds.
        unsafe { x86::tile_f32_avx512(a, &b[p * stride..][..k * NR], k) }
      } else {
        tile(a, &b[p * stride..][..k * NR], k)
      };
      #[cfg(not(target_arch = "x86_64"))]
      let acc = tile(a, &b[p * stride..][..k * NR], k);
      store_tile(c, &acc, i..(i + MR).min(m), NR * p..NR * p + NR, ldc, Epilogue::Bias);
      p += 1;
    }
  }
}

/// `epilogue(acc + 0)` into the rows `rows` and columns `cols` of `c` (row stride `ld`), with
/// safe slice writes: `c` holds at least the last row's `cols.end`.
fn store_tile(
  c: &mut [f32],
  acc: &[[f32; NR]; MR],
  rows: std::ops::Range<usize>,
  cols: std::ops::Range<usize>,
  ld: usize,
  epilogue: Epilogue,
) {
  let len = cols.len();
  store_tile_bias(c, acc, rows, cols, &ZEROS[..len], ld, epilogue);
}

fn store_tile_bias(
  c: &mut [f32],
  acc: &[[f32; NR]; MR],
  rows: std::ops::Range<usize>,
  cols: std::ops::Range<usize>,
  bias: &[f32],
  ld: usize,
  epilogue: Epilogue,
) {
  for (r, acc) in rows.zip(acc) {
    let c = &mut c[r * ld + cols.start..][..cols.len()];
    finish(c, &acc[..cols.len()], bias, epilogue);
  }
}

/// `c = epilogue(a·b + bias)` for `args.m` rows of `a` (row stride `args.lda`, `args.k` long) and
/// `b` as `panels` covering `args.n` output columns, on this thread. `bias` has at least
/// `args.n` entries.
pub fn product_bias(a: &[f32], b: &[f32], bias: &[f32], c: &mut [f32], args: ProductBiasArgs) {
  let ProductBiasArgs { lda, m, n, k, ldc, epilogue } = args;
  if m == 0 || n == 0 || k == 0 {
    return;
  }
  let panels = n.div_ceil(NR);
  assert!(
    b.len() >= panels * k * NR && bias.len() >= n,
    "product_bias: b={} need={}, bias={} need={n}",
    b.len(),
    panels * k * NR,
    bias.len()
  );
  let need = (m - 1)
    .checked_mul(ldc)
    .and_then(|rows| rows.checked_add(n))
    .expect("product_bias: the output size overflows usize");
  assert!(n <= ldc && c.len() >= need, "product_bias: c has {} values, needs {need}", c.len());
  let stride = k * NR;
  #[cfg(target_arch = "x86_64")]
  let use_avx512 = super::x86::avx512f();
  for i in (0..m).step_by(MR) {
    let rows = i..(i + MR).min(m);
    let a = clamped_rows(a, lda, k, i, m);
    let mut p = 0;
    #[cfg(target_arch = "x86_64")]
    if use_avx512 {
      while p + 1 < panels {
        // SAFETY: CPU has AVX-512F and both panels are in bounds.
        let (acc0, acc1) = unsafe {
          x86::tile_f32_avx512_x2(
            a,
            &b[p * stride..][..stride],
            &b[(p + 1) * stride..][..stride],
            k,
          )
        };
        let col0 = NR * p;
        let len0 = NR.min(n - col0);
        store_tile_bias(
          c,
          &acc0,
          rows.clone(),
          col0..col0 + len0,
          &bias[col0..][..len0],
          ldc,
          epilogue,
        );
        let col1 = NR * (p + 1);
        let len1 = NR.min(n - col1);
        store_tile_bias(
          c,
          &acc1,
          rows.clone(),
          col1..col1 + len1,
          &bias[col1..][..len1],
          ldc,
          epilogue,
        );
        p += 2;
      }
    }
    while p < panels {
      #[cfg(target_arch = "x86_64")]
      let acc = if use_avx512 {
        // SAFETY: CPU has AVX-512F and panel is in bounds.
        unsafe { x86::tile_f32_avx512(a, &b[p * stride..][..stride], k) }
      } else {
        tile(a, &b[p * stride..][..stride], k)
      };
      #[cfg(not(target_arch = "x86_64"))]
      let acc = tile(a, &b[p * stride..][..stride], k);
      let col = NR * p;
      let len = NR.min(n - col);
      store_tile_bias(c, &acc, rows.clone(), col..col + len, &bias[col..][..len], ldc, epilogue);
      p += 1;
    }
  }
}

const ZEROS: [f32; NR] = [0.0; NR];

/// Raw pointer wrapper for threads writing disjoint regions.
pub(crate) struct Out<T = f32>(pub(crate) *mut T);

impl<T> Clone for Out<T> {
  fn clone(&self) -> Self {
    *self
  }
}

impl<T> Copy for Out<T> {}

// SAFETY: the writers' regions don't overlap.
unsafe impl<T> Send for Out<T> {}
unsafe impl<T> Sync for Out<T> {}

impl<T> Out<T> {
  #[inline]
  pub(crate) fn ptr(self) -> *mut T {
    self.0
  }

  /// # Safety
  /// The returned slice must lie inside the underlying allocation and not alias any concurrent
  /// access.
  #[inline]
  pub(crate) unsafe fn slice_mut<'a>(self, offset: usize, len: usize) -> &'a mut [T] {
    // SAFETY: guaranteed by caller.
    unsafe { std::slice::from_raw_parts_mut(self.0.add(offset), len) }
  }
}

/// `c = epilogue(acc + bias)`, as long as `c`.
fn finish(c: &mut [f32], acc: &[f32], bias: &[f32], epilogue: Epilogue) {
  #[cfg(target_arch = "x86_64")]
  {
    if c.len() >= 16
      && matches!(
        epilogue,
        Epilogue::Bias | Epilogue::Relu | Epilogue::Residual(_) | Epilogue::Silu
      )
      && super::x86::avx512f()
    {
      // SAFETY: the CPU has AVX-512F (and AVX2+FMA).
      return unsafe { finish_avx512(c, acc, bias, epilogue) };
    }
    if super::x86::avx2() {
      // SAFETY: the CPU has AVX2 and FMA.
      return unsafe { finish_avx2(c, acc, bias, epilogue) };
    }
  }
  finish_scalar(c, acc, bias, epilogue);
}

#[inline(always)]
fn finish_scalar(c: &mut [f32], acc: &[f32], bias: &[f32], epilogue: Epilogue) {
  let v = acc.iter().zip(bias).map(|(a, b)| a + b);
  match epilogue {
    Epilogue::Bias => c.iter_mut().zip(v).for_each(|(c, v)| *c = v),
    Epilogue::Silu => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::silu(v)),
    Epilogue::Relu => c.iter_mut().zip(v).for_each(|(c, v)| *c = v.max(0.0)),
    Epilogue::Residual(alpha) => c.iter_mut().zip(v).for_each(|(c, v)| *c += alpha * v),
    Epilogue::Gelu => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::gelu(v)),
    Epilogue::GeluResidual => c.iter_mut().zip(v).for_each(|(c, v)| *c += ops::gelu(v)),
    // As the GPU's: tanh(±10) is ±1 in f32.
    Epilogue::Tanh => c.iter_mut().zip(v).for_each(|(c, v)| *c = v.clamp(-10.0, 10.0).tanh()),
    Epilogue::SwishR => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::swish_r(v)),
    Epilogue::SwishL => c.iter_mut().zip(v).for_each(|(c, v)| *c = ops::swish_l(v)),
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn finish_avx2(c: &mut [f32], acc: &[f32], bias: &[f32], epilogue: Epilogue) {
  finish_scalar(c, acc, bias, epilogue);
}

/// 16-wide AVX-512F epilogue for `Bias`, `Relu`, `Residual`, and `Silu`; tails and other
/// epilogues delegate to `finish_avx2`.
///
/// # Safety
/// Caller must verify `super::x86::avx512f()` (which implies AVX2+FMA+AVX-512F).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn finish_avx512(c: &mut [f32], acc: &[f32], bias: &[f32], epilogue: Epilogue) {
  use std::arch::x86_64::*;

  let n = c.len().min(acc.len()).min(bias.len());
  let n16 = n / 16 * 16;
  let (cp, ap, bp) = (c.as_mut_ptr(), acc.as_ptr(), bias.as_ptr());
  match epilogue {
    Epilogue::Bias => {
      for i in (0..n16).step_by(16) {
        // SAFETY: `i + 16 <= n16 <= n`.
        unsafe {
          let v = _mm512_add_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)));
          _mm512_storeu_ps(cp.add(i), v);
        }
      }
    }
    Epilogue::Relu => {
      let zero = _mm512_setzero_ps();
      for i in (0..n16).step_by(16) {
        // SAFETY: `i + 16 <= n16 <= n`; `zero` as src2 matches `f32::max(v, 0.0)` on NaN/-0.0.
        unsafe {
          let v = _mm512_add_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)));
          _mm512_storeu_ps(cp.add(i), _mm512_max_ps(v, zero));
        }
      }
    }
    Epilogue::Residual(alpha) => {
      let va = _mm512_set1_ps(alpha);
      for i in (0..n16).step_by(16) {
        // SAFETY: `i + 16 <= n16 <= n`; separate mul + add matches Rust's `*c += alpha * v`.
        unsafe {
          let v = _mm512_add_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)));
          let prev = _mm512_loadu_ps(cp.add(i));
          _mm512_storeu_ps(cp.add(i), _mm512_add_ps(prev, _mm512_mul_ps(va, v)));
        }
      }
    }
    Epilogue::Silu => {
      let sign = _mm512_set1_epi32(i32::MIN);
      let one = _mm512_set1_ps(1.0);
      for i in (0..n16).step_by(16) {
        // SAFETY: `i + 16 <= n16 <= n`; `_mm512_xor_epi32` requires only AVX-512F.
        unsafe {
          let v = _mm512_add_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)));
          let neg = _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(v), sign));
          let e = ops::exp_avx512(neg);
          _mm512_storeu_ps(cp.add(i), _mm512_div_ps(v, _mm512_add_ps(one, e)));
        }
      }
    }
    _ => {
      return finish_avx2(c, acc, bias, epilogue);
    }
  }
  if n16 < n {
    finish_avx2(&mut c[n16..n], &acc[n16..n], &bias[n16..n], epilogue);
  }
}

/// `MR` rows of `a` times a panel `b` `[k][NR]`.
fn tile(a: [&[f32]; MR], b: &[f32], k: usize) -> [[f32; NR]; MR] {
  #[cfg(target_arch = "x86_64")]
  if super::x86::avx2() {
    // SAFETY: the CPU has AVX2 and FMA.
    return unsafe { x86::tile(a, b, k) };
  }

  #[cfg(target_arch = "aarch64")]
  return neon::tile(a, b, k);
  #[allow(unreachable_code)]
  {
    let mut acc = [[0.0; NR]; MR];
    for (kk, b) in b.as_chunks::<NR>().0.iter().take(k).enumerate() {
      for (acc, a) in acc.iter_mut().zip(a) {
        for (c, b) in acc.iter_mut().zip(b) {
          *c += a[kk] * b;
        }
      }
    }

    acc
  }
}

/// Copies four rows of Q8_0 block scales into panel layout `[blk][N]`.
///
/// # Safety
/// `r0 + 4` rows of `w` must exist and `d` must hold at least `(w.k / 32) * N` floats with
/// `j0 + 4 <= N`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn pack_scales_4<const N: usize>(w: &Q8, r0: usize, j0: usize, d: &mut [f32]) {
  let blocks = w.k / 32;
  for j in 0..4 {
    let src = &w.d[(r0 + j) * blocks..][..blocks];
    for (blk, &s) in src.iter().enumerate() {
      // SAFETY: guaranteed by caller.
      unsafe { *d.get_unchecked_mut(blk * N + j0 + j) = s };
    }
  }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
  use std::arch::x86_64::*;

  use super::{F16Vnni, MR, NR, Q8, Q8Packed};

  /// Per-32 signed integer bound for 13-bit × 13-bit `vpdpwssd`: `32 * 8191^2 = 2,146,959,392 <
  /// i32::MAX`, guaranteeing zero `i32` wraparound for any inputs.
  pub const Q13_MAX: f32 = 8191.0;
  const Q13_MAX_I16: i16 = 8191;

  /// Streams stacked `F16` tensors into `[panel][k / 2][NR][2]` `i16` weights scaled per 32
  /// elements to `[-8191, 8191]` and `[panel][k / 32][NR]` `f32` scales through a 16-row L1
  /// scratch buffer. Returns `Ok(None)` if any weight is non-finite so the caller falls back to
  /// `Weights::F16`.
  pub fn stream_f16_vnni(
    ws: &[super::Tensor],
    n: usize,
    k: usize,
  ) -> super::Result<Option<F16Vnni>> {
    let blocks = k / 32;
    let panels = n.div_ceil(NR);
    let kq = k * NR;
    let kd = blocks * NR;
    let mut q = vec![0i16; panels * kq];
    let mut d = vec![0.0f32; panels * kd];
    let mut row_q = vec![0i16; NR * k];
    let mut row_d = vec![0.0f32; NR * blocks];
    let use_avx2 = crate::cpu::x86::avx2();
    let use_f16c = crate::cpu::x86::avx2_f16c();
    let mut panel = 0usize;
    let mut row_in_panel = 0usize;
    let mut blk_in_row = 0usize;
    let mut non_finite = false;
    let mut rem = [0u8; 64];
    let mut rem_len = 0usize;

    let mut push_block = |blk_bytes: &[u8; 64]| -> bool {
      let dst_q = &mut row_q[row_in_panel * k + blk_in_row * 32..][..32];
      let scale = if use_f16c {
        // SAFETY: `blk_bytes` is 64 bytes, `dst_q` is 32 i16s, and CPU has AVX2+FMA+F16C.
        unsafe { quantize_f16_block_avx2(blk_bytes.as_ptr(), dst_q.as_mut_ptr()) }
      } else {
        quantize_f16_block_scalar(blk_bytes, dst_q.try_into().unwrap())
      };
      let Some(scale) = scale else {
        return false;
      };
      row_d[row_in_panel * blocks + blk_in_row] = scale;
      blk_in_row += 1;
      if blk_in_row == blocks {
        blk_in_row = 0;
        row_in_panel += 1;
        if row_in_panel == NR {
          let pq = &mut q[panel * kq..][..kq];
          let pd = &mut d[panel * kd..][..kd];
          if use_avx2 {
            // SAFETY: `row_q` holds `NR * k` i16s, `row_d` holds `NR * blocks` f32s, and CPU has AVX2.
            unsafe { pack_i16_rows_avx2(&row_q, &row_d, k, pq, pd) };
          } else {
            pack_i16_rows_scalar(&row_q, &row_d, k, NR, pq, pd);
          }
          panel += 1;
          row_in_panel = 0;
        }
      }
      true
    };

    for t in ws {
      t.read(64 << 15, |_, mut piece| {
        while !piece.is_empty() && !non_finite {
          if rem_len == 0 && piece.len() >= 64 {
            let (full, tail) = piece.as_chunks::<64>();
            for b in full {
              if !push_block(b) {
                non_finite = true;
                return;
              }
            }
            piece = tail;
          } else {
            let take = (64 - rem_len).min(piece.len());
            rem[rem_len..rem_len + take].copy_from_slice(&piece[..take]);
            rem_len += take;
            piece = &piece[take..];
            if rem_len == 64 {
              let full = rem;
              rem_len = 0;
              if !push_block(&full) {
                non_finite = true;
                return;
              }
            }
          }
        }
      })?;
      if non_finite {
        return Ok(None);
      }
    }
    if row_in_panel > 0 {
      let pq = &mut q[panel * kq..][..kq];
      let pd = &mut d[panel * kd..][..kd];
      pack_i16_rows_scalar(&row_q, &row_d, k, row_in_panel, pq, pd);
    }
    Ok(Some(F16Vnni { q, d }))
  }

  fn quantize_f16_block_scalar(src: &[u8; 64], dst_q: &mut [i16; 32]) -> Option<f32> {
    let mut vals = [0.0f32; 32];
    let mut max = 0.0f32;
    for (v, b) in vals.iter_mut().zip(src.as_chunks::<2>().0) {
      let x = half::f16::from_le_bytes(*b).to_f32();
      if !x.is_finite() {
        return None;
      }
      *v = x;
      max = max.max(x.abs());
    }
    let d = max / Q13_MAX;
    let id = if max > 0.0 { Q13_MAX / max } else { 0.0 };
    for (q, &x) in dst_q.iter_mut().zip(&vals) {
      *q = (x * id).round_ties_even().clamp(-Q13_MAX, Q13_MAX) as i16;
    }
    Some(d)
  }

  #[target_feature(enable = "avx2,fma,f16c")]
  unsafe fn quantize_f16_block_avx2(src: *const u8, dst_q: *mut i16) -> Option<f32> {
    let exp_mask = _mm256_set1_epi16(0x7c00);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
    let lo_lim = _mm256_set1_epi16(-Q13_MAX_I16);
    let hi_lim = _mm256_set1_epi16(Q13_MAX_I16);
    // SAFETY: caller guarantees `src` has 64 readable bytes and `dst_q` has 32 writable i16s.
    unsafe {
      let h0 = _mm256_loadu_si256(src.cast());
      let h1 = _mm256_loadu_si256(src.add(32).cast());
      let nf0 = _mm256_cmpeq_epi16(_mm256_and_si256(h0, exp_mask), exp_mask);
      let nf1 = _mm256_cmpeq_epi16(_mm256_and_si256(h1, exp_mask), exp_mask);
      if _mm256_movemask_epi8(_mm256_or_si256(nf0, nf1)) != 0 {
        return None;
      }
      let v0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h0));
      let v1 = _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(h0));
      let v2 = _mm256_cvtph_ps(_mm256_castsi256_si128(h1));
      let v3 = _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(h1));
      let m0 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
      let m1 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
      let m = _mm256_max_ps(m0, m1);
      let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
      let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
      let max = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<1>(m, m)));
      let d = max / Q13_MAX;
      let id = _mm256_set1_ps(if max > 0.0 { Q13_MAX / max } else { 0.0 });
      let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, id));
      let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, id));
      let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, id));
      let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, id));
      let lo = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(i0, i1));
      let hi = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(i2, i3));
      let lo = _mm256_min_epi16(_mm256_max_epi16(lo, lo_lim), hi_lim);
      let hi = _mm256_min_epi16(_mm256_max_epi16(hi, lo_lim), hi_lim);
      _mm256_storeu_si256(dst_q.cast(), lo);
      _mm256_storeu_si256(dst_q.add(16).cast(), hi);
      Some(d)
    }
  }

  fn pack_i16_rows_scalar(
    wq: &[i16],
    wd: &[f32],
    k: usize,
    valid: usize,
    q: &mut [i16],
    d: &mut [f32],
  ) {
    let blocks = k / 32;
    for j in 0..valid {
      for (l, w_pair) in
        q.as_chunks_mut::<{ 2 * NR }>().0.iter_mut().zip(wq[j * k..][..k].as_chunks::<2>().0)
      {
        l[2 * j] = w_pair[0];
        l[2 * j + 1] = w_pair[1];
      }
      for (dst, &src) in d.iter_mut().skip(j).step_by(NR).zip(&wd[j * blocks..][..blocks]) {
        *dst = src;
      }
    }
  }

  /// AVX2-vectorized packing of a full 16-row `i16` panel `[NR][k]` into `[k / 2][16][2]` `i16`
  /// and `[k / 32][16]` `f32` scales: transposes 4 rows × 8 i32-pairs in registers.
  #[target_feature(enable = "avx2")]
  fn pack_i16_rows_avx2(wq: &[i16], wd: &[f32], k: usize, q: &mut [i16], d: &mut [f32]) {
    let blocks = k / 32;
    let qp = q.as_mut_ptr();
    for j0 in (0..NR).step_by(4) {
      // SAFETY: `wq` has `NR * k` i16s, `wd` has `NR * blocks` f32s, `k` is a multiple of 32, and
      // `q` has `k * NR` i16s.
      unsafe {
        let wp = [0, 1, 2, 3].map(|j| wq.as_ptr().add((j0 + j) * k));
        for kk in (0..k).step_by(16) {
          let pair0 = kk / 2;
          let v0 = _mm256_loadu_si256(wp[0].add(kk).cast());
          let v1 = _mm256_loadu_si256(wp[1].add(kk).cast());
          let v2 = _mm256_loadu_si256(wp[2].add(kk).cast());
          let v3 = _mm256_loadu_si256(wp[3].add(kk).cast());
          let t0 = _mm256_unpacklo_epi32(v0, v1);
          let t1 = _mm256_unpackhi_epi32(v0, v1);
          let t2 = _mm256_unpacklo_epi32(v2, v3);
          let t3 = _mm256_unpackhi_epi32(v2, v3);
          let u0 = _mm256_unpacklo_epi64(t0, t2);
          let u1 = _mm256_unpackhi_epi64(t0, t2);
          let u2 = _mm256_unpacklo_epi64(t1, t3);
          let u3 = _mm256_unpackhi_epi64(t1, t3);
          let base = qp.add(pair0 * 2 * NR + 2 * j0);
          _mm_storeu_si128(base.cast(), _mm256_castsi256_si128(u0));
          _mm_storeu_si128(base.add(2 * NR).cast(), _mm256_castsi256_si128(u1));
          _mm_storeu_si128(base.add(4 * NR).cast(), _mm256_castsi256_si128(u2));
          _mm_storeu_si128(base.add(6 * NR).cast(), _mm256_castsi256_si128(u3));
          _mm_storeu_si128(base.add(8 * NR).cast(), _mm256_extracti128_si256::<1>(u0));
          _mm_storeu_si128(base.add(10 * NR).cast(), _mm256_extracti128_si256::<1>(u1));
          _mm_storeu_si128(base.add(12 * NR).cast(), _mm256_extracti128_si256::<1>(u2));
          _mm_storeu_si128(base.add(14 * NR).cast(), _mm256_extracti128_si256::<1>(u3));
        }
        for j in 0..4 {
          let src = &wd[(j0 + j) * blocks..][..blocks];
          for (blk, &s) in src.iter().enumerate() {
            *d.get_unchecked_mut(blk * NR + j0 + j) = s;
          }
        }
      }
    }
  }

  /// Streams stacked `Q8_0` tensors directly into `[panel][k / 2][NR][2]` `i8` weights and
  /// `[panel][k / 32][NR]` `f32` scales through a 16-row L1 scratch buffer, avoiding a full
  /// intermediate row-major `Q8` allocation.
  pub fn stream_q8_i8_packed(ws: &[super::Tensor], n: usize, k: usize) -> super::Result<Q8Packed> {
    if !k.is_multiple_of(32) {
      super::bail!("Q8_0 rows of {k} weights are not a multiple of 32");
    }
    if ws.iter().any(|t| t.dims[0] != k) {
      super::bail!("linear layer: Q8_0 rows are {} wide, not {k}", ws[0].dims[0]);
    }
    let blocks = k / 32;
    let panels = n.div_ceil(NR);
    let kq = k * NR;
    let kd = blocks * NR;
    let mut q = vec![0i8; panels * kq];
    let mut d = vec![0.0f32; panels * kd];
    let mut row_q = vec![0i8; NR * k];
    let mut row_d = vec![0.0f32; NR * blocks];
    let use_avx2 = crate::cpu::x86::avx2();
    let mut panel = 0usize;
    let mut row_in_panel = 0usize;
    let mut blk_in_row = 0usize;

    for t in ws {
      t.read(34 << 15, |_, piece| {
        for b in piece.as_chunks::<34>().0 {
          row_d[row_in_panel * blocks + blk_in_row] =
            half::f16::from_le_bytes([b[0], b[1]]).to_f32();
          let dst = &mut row_q[row_in_panel * k + blk_in_row * 32..][..32];
          // SAFETY: `i8` and `u8` have identical size and alignment (1); reading 32 bytes from `b[2..34]`.
          let src = unsafe { std::slice::from_raw_parts(b[2..].as_ptr().cast::<i8>(), 32) };
          dst.copy_from_slice(src);
          blk_in_row += 1;
          if blk_in_row == blocks {
            blk_in_row = 0;
            row_in_panel += 1;
            if row_in_panel == NR {
              let pq = &mut q[panel * kq..][..kq];
              let pd = &mut d[panel * kd..][..kd];
              if use_avx2 {
                // SAFETY: `row_q` holds `NR * k` i8s, `row_d` holds `NR * blocks` f32s, and CPU has AVX2.
                unsafe { pack_q8_i8_rows_avx2(&row_q, &row_d, k, pq, pd) };
              } else {
                pack_q8_i8_rows_scalar(&row_q, &row_d, k, NR, pq, pd);
              }
              panel += 1;
              row_in_panel = 0;
            }
          }
        }
      })?;
    }
    if row_in_panel > 0 {
      let pq = &mut q[panel * kq..][..kq];
      let pd = &mut d[panel * kd..][..kd];
      pack_q8_i8_rows_scalar(&row_q, &row_d, k, row_in_panel, pq, pd);
    }
    Ok(Q8Packed { q, d })
  }

  /// Packs all `n` rows of `w` once into `[panel][k / 2][NR][2]` `i8` weights and
  /// `[panel][k / 32][NR]` `f32` scales, zero-padding rows `>= n`.
  #[cfg(test)]
  pub fn pack_q8_i8_all(w: &Q8, n: usize) -> Q8Packed {
    let k = w.k;
    let panels = n.div_ceil(NR);
    let kq = k * NR;
    let kd = (k / 32) * NR;
    let mut q = vec![0i8; panels * kq];
    let mut d = vec![0.0f32; panels * kd];
    let use_avx2 = crate::cpu::x86::avx2();
    for p in 0..panels {
      let pq = &mut q[p * kq..][..kq];
      let pd = &mut d[p * kd..][..kd];
      if NR * p + NR <= n && use_avx2 {
        // SAFETY: full 16-row panel is in bounds and CPU has AVX2.
        unsafe {
          let row0 = NR * p;
          let blocks = k / 32;
          pack_q8_i8_rows_avx2(
            &w.q[row0 * k..][..NR * k],
            &w.d[row0 * blocks..][..NR * blocks],
            k,
            pq,
            pd,
          );
        }
      } else {
        pack_q8_i8_scalar(w, n, p, pq, pd);
      }
    }
    Q8Packed { q, d }
  }

  fn pack_q8_i8_rows_scalar(
    wq: &[i8],
    wd: &[f32],
    k: usize,
    valid: usize,
    q: &mut [i8],
    d: &mut [f32],
  ) {
    let blocks = k / 32;
    for j in 0..valid {
      for (l, w_pair) in
        q.as_chunks_mut::<{ 2 * NR }>().0.iter_mut().zip(wq[j * k..][..k].as_chunks::<2>().0)
      {
        l[2 * j] = w_pair[0];
        l[2 * j + 1] = w_pair[1];
      }
      for (dst, &src) in d.iter_mut().skip(j).step_by(NR).zip(&wd[j * blocks..][..blocks]) {
        *dst = src;
      }
    }
  }

  #[cfg(test)]
  pub(super) fn pack_q8_i8_scalar(w: &Q8, n: usize, p: usize, q: &mut [i8], d: &mut [f32]) {
    let k = w.k;
    let blocks = k / 32;
    let row0 = NR * p;
    let valid = (n - row0).min(NR);
    pack_q8_i8_rows_scalar(
      &w.q[row0 * k..][..valid * k],
      &w.d[row0 * blocks..][..valid * blocks],
      k,
      valid,
      q,
      d,
    );
  }

  /// AVX2-vectorized packing of a full 16-row panel `[NR][k]` into `[k / 2][16][2]` `i8` and
  /// `[k / 32][16]` `f32` scales: transposes 4 rows × 16 bytes into 8 × 8-byte stores using
  /// `unpacklo/hi_epi16`, `unpacklo/hi_epi32`, and `unpacklo/hi_epi64`.
  #[target_feature(enable = "avx2")]
  fn pack_q8_i8_rows_avx2(wq: &[i8], wd: &[f32], k: usize, q: &mut [i8], d: &mut [f32]) {
    let blocks = k / 32;
    let qp = q.as_mut_ptr();
    for j0 in (0..NR).step_by(4) {
      // SAFETY: `wq` has `NR * k` i8s, `wd` has `NR * blocks` f32s, `k` is a multiple of 32, and
      // `q` has `k * NR` i8s.
      unsafe {
        let wp = [0, 1, 2, 3].map(|j| wq.as_ptr().add((j0 + j) * k));
        for kk in (0..k).step_by(16) {
          let pair0 = kk / 2;
          let v0 = _mm_loadu_si128(wp[0].add(kk).cast());
          let v1 = _mm_loadu_si128(wp[1].add(kk).cast());
          let v2 = _mm_loadu_si128(wp[2].add(kk).cast());
          let v3 = _mm_loadu_si128(wp[3].add(kk).cast());
          let t0 = _mm_unpacklo_epi16(v0, v1);
          let t1 = _mm_unpackhi_epi16(v0, v1);
          let t2 = _mm_unpacklo_epi16(v2, v3);
          let t3 = _mm_unpackhi_epi16(v2, v3);
          let u0 = _mm_unpacklo_epi32(t0, t2);
          let u1 = _mm_unpackhi_epi32(t0, t2);
          let u2 = _mm_unpacklo_epi32(t1, t3);
          let u3 = _mm_unpackhi_epi32(t1, t3);
          let base = qp.add(pair0 * 2 * NR + 2 * j0);
          _mm_storel_epi64(base.cast(), u0);
          _mm_storel_epi64(base.add(2 * NR).cast(), _mm_unpackhi_epi64(u0, u0));
          _mm_storel_epi64(base.add(4 * NR).cast(), u1);
          _mm_storel_epi64(base.add(6 * NR).cast(), _mm_unpackhi_epi64(u1, u1));
          _mm_storel_epi64(base.add(8 * NR).cast(), u2);
          _mm_storel_epi64(base.add(10 * NR).cast(), _mm_unpackhi_epi64(u2, u2));
          _mm_storel_epi64(base.add(12 * NR).cast(), u3);
          _mm_storel_epi64(base.add(14 * NR).cast(), _mm_unpackhi_epi64(u3, u3));
        }
        for j in 0..4 {
          let src = &wd[(j0 + j) * blocks..][..blocks];
          for (blk, &s) in src.iter().enumerate() {
            *d.get_unchecked_mut(blk * NR + j0 + j) = s;
          }
        }
      }
    }
  }

  /// AVX2 + F16C packing of a full 16-row `F16` panel into `[k][16]` `f32`, converting 4 rows ×
  /// 8 `f16`s at a time and transposing in-lane into contiguous 16-byte stores.
  #[target_feature(enable = "avx2,f16c")]
  pub fn pack_f16_f32_avx2(w: &[half::f16], k: usize, row0: usize, out: &mut [f32]) {
    let op = out.as_mut_ptr();
    let wp_base: *const u16 = w.as_ptr().cast();
    for j0 in (0..NR).step_by(4) {
      let r0 = row0 + j0;
      // SAFETY: `r0 + 3 < n`, `k` is a multiple of 8, and `out` has `k * NR` floats.
      unsafe {
        let wp = [0, 1, 2, 3].map(|j| wp_base.add((r0 + j) * k));
        for kk in (0..k).step_by(8) {
          let v0 = _mm256_cvtph_ps(_mm_loadu_si128(wp[0].add(kk).cast()));
          let v1 = _mm256_cvtph_ps(_mm_loadu_si128(wp[1].add(kk).cast()));
          let v2 = _mm256_cvtph_ps(_mm_loadu_si128(wp[2].add(kk).cast()));
          let v3 = _mm256_cvtph_ps(_mm_loadu_si128(wp[3].add(kk).cast()));
          let t0 = _mm256_unpacklo_ps(v0, v1);
          let t1 = _mm256_unpackhi_ps(v0, v1);
          let t2 = _mm256_unpacklo_ps(v2, v3);
          let t3 = _mm256_unpackhi_ps(v2, v3);
          let r0v = _mm256_shuffle_ps::<0x44>(t0, t2);
          let r1v = _mm256_shuffle_ps::<0xEE>(t0, t2);
          let r2v = _mm256_shuffle_ps::<0x44>(t1, t3);
          let r3v = _mm256_shuffle_ps::<0xEE>(t1, t3);
          let base = op.add(kk * NR + j0);
          _mm_storeu_ps(base, _mm256_castps256_ps128(r0v));
          _mm_storeu_ps(base.add(NR), _mm256_castps256_ps128(r1v));
          _mm_storeu_ps(base.add(2 * NR), _mm256_castps256_ps128(r2v));
          _mm_storeu_ps(base.add(3 * NR), _mm256_castps256_ps128(r3v));
          _mm_storeu_ps(base.add(4 * NR), _mm256_extractf128_ps::<1>(r0v));
          _mm_storeu_ps(base.add(5 * NR), _mm256_extractf128_ps::<1>(r1v));
          _mm_storeu_ps(base.add(6 * NR), _mm256_extractf128_ps::<1>(r2v));
          _mm_storeu_ps(base.add(7 * NR), _mm256_extractf128_ps::<1>(r3v));
        }
      }
    }
  }

  /// Rows `x` per 32 values as i16 `q` and a scale `d`: q = round(x / d), d = max|x| / 32767.
  #[target_feature(enable = "avx2,fma")]
  pub fn quantize(x: &[f32], q: &mut [i16], d: &mut [f32]) {
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
    for ((x, q), d) in x.as_chunks::<32>().0.iter().zip(q.as_chunks_mut::<32>().0).zip(d) {
      // SAFETY: four loads of 8 of the 32 floats; two stores of 16 of the 32 i16.
      unsafe {
        let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(x.as_ptr().add(8 * i)));
        let m = v.iter().fold(_mm256_setzero_ps(), |m, v| _mm256_max_ps(m, _mm256_and_ps(*v, abs)));
        let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let max = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<1>(m, m)));
        *d = max / 32767.0;
        let id = _mm256_set1_ps(if max > 0.0 { 32767.0 / max } else { 0.0 });
        let i = v.map(|v| _mm256_cvtps_epi32(_mm256_mul_ps(v, id)));
        // packs interleaves 128-bit lanes: 0..4 8..12 4..8 12..16, back in order by permute.
        let lo = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(i[0], i[1]));
        let hi = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(i[2], i[3]));
        _mm256_storeu_si256(q.as_mut_ptr().cast(), lo);
        _mm256_storeu_si256(q.as_mut_ptr().add(16).cast(), hi);
      }
    }
  }

  /// Rows `x` per 32 values as i16 `q` clamped to `[-scale_max, scale_max]` and scale
  /// `d = max|x| / scale_max`.
  #[target_feature(enable = "avx2,fma")]
  pub fn quantize_scaled(x: &[f32], q: &mut [i16], d: &mut [f32], scale_max: f32) {
    debug_assert!(scale_max.is_finite() && (1.0..=32767.0).contains(&scale_max));
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
    let lo_lim = _mm256_set1_epi16(-(scale_max as i16));
    let hi_lim = _mm256_set1_epi16(scale_max as i16);
    for ((x, q), d) in x.as_chunks::<32>().0.iter().zip(q.as_chunks_mut::<32>().0).zip(d) {
      // SAFETY: four loads of 8 of the 32 floats; two stores of 16 of the 32 i16.
      unsafe {
        let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(x.as_ptr().add(8 * i)));
        let m = v.iter().fold(_mm256_setzero_ps(), |m, v| _mm256_max_ps(m, _mm256_and_ps(*v, abs)));
        let m = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        let max = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps::<1>(m, m)));
        *d = max / scale_max;
        let id = _mm256_set1_ps(if max > 0.0 { scale_max / max } else { 0.0 });
        let i = v.map(|v| _mm256_cvtps_epi32(_mm256_mul_ps(v, id)));
        // packs interleaves 128-bit lanes: 0..4 8..12 4..8 12..16, back in order by permute.
        let lo = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(i[0], i[1]));
        let hi = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(i[2], i[3]));
        let lo = _mm256_min_epi16(_mm256_max_epi16(lo, lo_lim), hi_lim);
        let hi = _mm256_min_epi16(_mm256_max_epi16(hi, lo_lim), hi_lim);
        _mm256_storeu_si256(q.as_mut_ptr().cast(), lo);
        _mm256_storeu_si256(q.as_mut_ptr().add(16).cast(), hi);
      }
    }
  }

  /// Panel `p` of `w` (`n` rows) for `tile_i16`: values `[k / 2][NR][2]` (two of k per lane) and
  /// scales `[k / 32][NR]`, zeros past the last row.
  pub fn pack(w: &Q8, n: usize, p: usize, q: &mut [i16], d: &mut [f32]) {
    if NR * p + NR <= n && crate::cpu::x86::avx2() {
      // SAFETY: full 16-row panel is in bounds and CPU has AVX2.
      return unsafe { pack_full_avx2(w, NR * p, q, d) };
    }
    let k = w.k;
    for j in 0..NR {
      let row = NR * p + j;
      let lanes = q.as_chunks_mut::<{ 2 * NR }>().0.iter_mut().map(|q| &mut q[2 * j..][..2]);
      let scales = d.iter_mut().skip(j).step_by(NR);
      if row >= n {
        lanes.for_each(|l| l.fill(0));
        scales.for_each(|d| *d = 0.0);
        continue;
      }

      for (l, w) in lanes.zip(w.q[row * k..][..k].as_chunks::<2>().0) {
        l.copy_from_slice(&[w[0] as i16, w[1] as i16]);
      }

      for (d, w) in scales.zip(&w.d[row * k / 32..][..k / 32]) {
        *d = *w;
      }
    }
  }

  /// Rounds 4 `f32` lanes to nearest `f16` (ties to even), matching `super::to_half`.
  #[target_feature(enable = "avx2,fma")]
  #[inline]
  fn to_half_m128(v: __m128) -> __m128 {
    let round_const = _mm_set1_epi32(0xfff);
    let one = _mm_set1_epi32(1);
    let mask = _mm_set1_epi32(0xffff_e000u32 as i32);
    let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
    let sub_thresh = _mm_set1_ps(f32::from_bits(0x3880_0000));
    let sub_scale = _mm_set1_ps(16_777_216.0);
    let sub_inv = _mm_set1_ps(1.0 / 16_777_216.0);
    let bi = _mm_castps_si128(v);
    let add = _mm_add_epi32(round_const, _mm_and_si128(_mm_srli_epi32::<13>(bi), one));
    let norm = _mm_castsi128_ps(_mm_and_si128(_mm_add_epi32(bi, add), mask));
    let is_sub = _mm_cmplt_ps(_mm_and_ps(v, abs_mask), sub_thresh);
    let sub_v = _mm_mul_ps(
      _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm_mul_ps(v, sub_scale)),
      sub_inv,
    );
    _mm_blendv_ps(norm, sub_v, is_sub)
  }

  /// AVX2-vectorized f32 unpacking of a prepacked Q8_0 panel (`[k / 2][16][2]` `i8`) into
  /// `[k][16]` rounded to f16 (`to_half`), matching `pack_q8_f32_avx2` bit-for-bit.
  #[target_feature(enable = "avx2,fma")]
  pub fn pack_q8_packed_f32_avx2(packed: &Q8Packed, k: usize, p: usize, out: &mut [f32]) {
    let blocks = k / 32;
    let pq = packed.q[p * k * NR..][..k * NR].as_ptr();
    let pd = packed.d[p * blocks * NR..][..blocks * NR].as_ptr();
    let op = out.as_mut_ptr();
    for blk in 0..blocks {
      for j0 in (0..NR).step_by(4) {
        // SAFETY: panel `p` is zero-padded to `NR` rows, `k` is a multiple of 32, and `out` has
        // `k * NR` floats.
        unsafe {
          let sd = _mm_loadu_ps(pd.add(blk * NR + j0));
          for pair in 16 * blk..16 * blk + 16 {
            let raw = pq.add(pair * 2 * NR + 2 * j0).cast::<i64>().read_unaligned();
            let v16 = _mm_cvtepi8_epi16(_mm_cvtsi64_si128(raw));
            let k0 = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(v16));
            let k1 = _mm_srai_epi32::<16>(v16);
            let f0 = to_half_m128(_mm_mul_ps(_mm_cvtepi32_ps(k0), sd));
            let f1 = to_half_m128(_mm_mul_ps(_mm_cvtepi32_ps(k1), sd));
            let base = op.add(2 * pair * NR + j0);
            _mm_storeu_ps(base, f0);
            _mm_storeu_ps(base.add(NR), f1);
          }
        }
      }
    }
  }

  /// AVX2 + F16C packing of a full 16-row Q8_0 panel into `[k][16]` rounded to f16 (`to_half`),
  /// transposing 4 rows × 8 floats in-lane for contiguous 16-byte stores. When every scale in a
  /// 4-row block has `|d| < 511.0` (`|q * d| < 65408.0 < 65504.0`), hardware F16C round-trip is
  /// bit-exact with `to_half`; otherwise that block falls back to `to_half_m128`.
  #[target_feature(enable = "avx2,fma,f16c")]
  pub fn pack_q8_f32_f16c(w: &Q8, row0: usize, out: &mut [f32]) {
    let k = w.k;
    let blocks = k / 32;
    let op = out.as_mut_ptr();
    for j0 in (0..NR).step_by(4) {
      let r0 = row0 + j0;
      // SAFETY: `r0 + 3 < n`, `k` is a multiple of 32, and `out` has `k * NR` floats.
      unsafe {
        let wp = [0, 1, 2, 3].map(|j| w.q.as_ptr().add((r0 + j) * k));
        let dp = [0, 1, 2, 3].map(|j| w.d.as_ptr().add((r0 + j) * blocks));
        for blk in 0..blocks {
          let d = [0, 1, 2, 3].map(|j| *dp[j].add(blk));
          if d.iter().all(|s| s.abs() < 511.0) {
            let sd = d.map(|s| _mm256_set1_ps(s));
            for sub in 0..4 {
              let kk = blk * 32 + sub * 8;
              let mut vf = [_mm256_setzero_ps(); 4];
              for j in 0..4 {
                let raw = _mm_loadl_epi64(wp[j].add(kk).cast());
                let v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw)), sd[j]);
                vf[j] = _mm256_cvtph_ps(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v));
              }
              let t0 = _mm256_unpacklo_ps(vf[0], vf[1]);
              let t1 = _mm256_unpackhi_ps(vf[0], vf[1]);
              let t2 = _mm256_unpacklo_ps(vf[2], vf[3]);
              let t3 = _mm256_unpackhi_ps(vf[2], vf[3]);
              let r0v = _mm256_shuffle_ps::<0x44>(t0, t2);
              let r1v = _mm256_shuffle_ps::<0xEE>(t0, t2);
              let r2v = _mm256_shuffle_ps::<0x44>(t1, t3);
              let r3v = _mm256_shuffle_ps::<0xEE>(t1, t3);
              let base = op.add(kk * NR + j0);
              _mm_storeu_ps(base, _mm256_castps256_ps128(r0v));
              _mm_storeu_ps(base.add(NR), _mm256_castps256_ps128(r1v));
              _mm_storeu_ps(base.add(2 * NR), _mm256_castps256_ps128(r2v));
              _mm_storeu_ps(base.add(3 * NR), _mm256_castps256_ps128(r3v));
              _mm_storeu_ps(base.add(4 * NR), _mm256_extractf128_ps::<1>(r0v));
              _mm_storeu_ps(base.add(5 * NR), _mm256_extractf128_ps::<1>(r1v));
              _mm_storeu_ps(base.add(6 * NR), _mm256_extractf128_ps::<1>(r2v));
              _mm_storeu_ps(base.add(7 * NR), _mm256_extractf128_ps::<1>(r3v));
            }
          } else {
            let sd = d.map(|s| _mm_set1_ps(s));
            for sub in 0..8 {
              let kk = blk * 32 + sub * 4;
              let mut vf = [_mm_setzero_ps(); 4];
              for j in 0..4 {
                let raw = wp[j].add(kk).cast::<i32>().read_unaligned();
                let v =
                  _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw))), sd[j]);
                vf[j] = to_half_m128(v);
              }
              let t0 = _mm_unpacklo_ps(vf[0], vf[1]);
              let t1 = _mm_unpackhi_ps(vf[0], vf[1]);
              let t2 = _mm_unpacklo_ps(vf[2], vf[3]);
              let t3 = _mm_unpackhi_ps(vf[2], vf[3]);
              let r0v = _mm_movelh_ps(t0, t2);
              let r1v = _mm_movehl_ps(t2, t0);
              let r2v = _mm_movelh_ps(t1, t3);
              let r3v = _mm_movehl_ps(t3, t1);
              let base = op.add(kk * NR + j0);
              _mm_storeu_ps(base, r0v);
              _mm_storeu_ps(base.add(NR), r1v);
              _mm_storeu_ps(base.add(2 * NR), r2v);
              _mm_storeu_ps(base.add(3 * NR), r3v);
            }
          }
        }
      }
    }
  }

  /// AVX2-vectorized f32 packing of a full 16-row Q8_0 panel into `[k][16]` rounded to f16
  /// (`to_half`), transposing 4 rows × 4 floats in registers for contiguous 16-byte stores.
  #[target_feature(enable = "avx2,fma")]
  pub fn pack_q8_f32_avx2(w: &Q8, row0: usize, out: &mut [f32]) {
    let k = w.k;
    let blocks = k / 32;
    let op = out.as_mut_ptr();
    for j0 in (0..NR).step_by(4) {
      let r0 = row0 + j0;
      // SAFETY: `r0 + 3 < n`, `k` is a multiple of 32, and `out` has `k * NR` floats.
      unsafe {
        let wp = [0, 1, 2, 3].map(|j| w.q.as_ptr().add((r0 + j) * k));
        let dp = [0, 1, 2, 3].map(|j| w.d.as_ptr().add((r0 + j) * blocks));
        for blk in 0..blocks {
          let sd = [0, 1, 2, 3].map(|j| _mm_set1_ps(*dp[j].add(blk)));
          for sub in 0..8 {
            let kk = blk * 32 + sub * 4;
            let mut vf = [_mm_setzero_ps(); 4];
            for j in 0..4 {
              let raw = wp[j].add(kk).cast::<i32>().read_unaligned();
              let v = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw))), sd[j]);
              vf[j] = to_half_m128(v);
            }
            let t0 = _mm_unpacklo_ps(vf[0], vf[1]);
            let t1 = _mm_unpackhi_ps(vf[0], vf[1]);
            let t2 = _mm_unpacklo_ps(vf[2], vf[3]);
            let t3 = _mm_unpackhi_ps(vf[2], vf[3]);
            let r0v = _mm_movelh_ps(t0, t2);
            let r1v = _mm_movehl_ps(t2, t0);
            let r2v = _mm_movelh_ps(t1, t3);
            let r3v = _mm_movehl_ps(t3, t1);
            let base = op.add(kk * NR + j0);
            _mm_storeu_ps(base, r0v);
            _mm_storeu_ps(base.add(NR), r1v);
            _mm_storeu_ps(base.add(2 * NR), r2v);
            _mm_storeu_ps(base.add(3 * NR), r3v);
          }
        }
      }
    }
  }

  /// AVX2-vectorized packing of a full 16-row panel into `[k / 2][16][2]` i16 and `[k / 32][16]`
  /// f32 scales: transposes 4 rows × 8 i32-pairs in registers for contiguous 16-byte stores.
  #[target_feature(enable = "avx2")]
  fn pack_full_avx2(w: &Q8, row0: usize, q: &mut [i16], d: &mut [f32]) {
    let k = w.k;
    let qp = q.as_mut_ptr();
    for j0 in (0..NR).step_by(4) {
      let r0 = row0 + j0;
      // SAFETY: `r0 + 3 < n`, `k` is a multiple of 32, and `q` has `k * NR` i16s.
      unsafe {
        let wp = [0, 1, 2, 3].map(|j| w.q.as_ptr().add((r0 + j) * k));
        for kk in (0..k).step_by(16) {
          let pair0 = kk / 2;
          let v0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp[0].add(kk).cast()));
          let v1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp[1].add(kk).cast()));
          let v2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp[2].add(kk).cast()));
          let v3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(wp[3].add(kk).cast()));
          let t0 = _mm256_unpacklo_epi32(v0, v1);
          let t1 = _mm256_unpackhi_epi32(v0, v1);
          let t2 = _mm256_unpacklo_epi32(v2, v3);
          let t3 = _mm256_unpackhi_epi32(v2, v3);
          let u0 = _mm256_unpacklo_epi64(t0, t2);
          let u1 = _mm256_unpackhi_epi64(t0, t2);
          let u2 = _mm256_unpacklo_epi64(t1, t3);
          let u3 = _mm256_unpackhi_epi64(t1, t3);
          let base = qp.add(pair0 * 2 * NR + 2 * j0);
          _mm_storeu_si128(base.cast(), _mm256_castsi256_si128(u0));
          _mm_storeu_si128(base.add(2 * NR).cast(), _mm256_castsi256_si128(u1));
          _mm_storeu_si128(base.add(4 * NR).cast(), _mm256_castsi256_si128(u2));
          _mm_storeu_si128(base.add(6 * NR).cast(), _mm256_castsi256_si128(u3));
          _mm_storeu_si128(base.add(8 * NR).cast(), _mm256_extracti128_si256::<1>(u0));
          _mm_storeu_si128(base.add(10 * NR).cast(), _mm256_extracti128_si256::<1>(u1));
          _mm_storeu_si128(base.add(12 * NR).cast(), _mm256_extracti128_si256::<1>(u2));
          _mm_storeu_si128(base.add(14 * NR).cast(), _mm256_extracti128_si256::<1>(u3));
        }
        super::pack_scales_4::<NR>(w, r0, j0, d);
      }
    }
  }

  /// `tile_i16` and `tile_i16_evex`, the same but for the instruction.
  macro_rules! tile_i16 {
    ($(#[$doc:meta])* $name:ident, $features:literal, $dpwssd:ident) => {
      $(#[$doc])*
      #[target_feature(enable = $features)]
      pub fn $name(
        a: [&[i16]; MR],
        ad: [&[f32]; MR],
        q: &[i16],
        d: &[f32],
        k: usize,
      ) -> [[f32; NR]; MR] {
        let a = a.map(|s| &s[..k]);
        let ad = ad.map(|s| &s[..k / 32]);
        let (q, d) = (&q[..k * NR], &d[..k / 32 * NR]);
        let mut acc = [[_mm256_setzero_ps(); 2]; MR];
        for blk in 0..k / 32 {
          let mut sum = [[_mm256_setzero_si256(); 2]; MR];
          for pair in 16 * blk..16 * blk + 16 {
            // SAFETY: 32 i16 of the panel's row pair, and two i16 of each row of `a`.
            unsafe {
              let b0 = _mm256_loadu_si256(q.as_ptr().add(pair * 2 * NR).cast());
              let b1 = _mm256_loadu_si256(q.as_ptr().add(pair * 2 * NR + NR).cast());
              for (s, a) in sum.iter_mut().zip(a) {
                let v = _mm256_set1_epi32(a.as_ptr().add(2 * pair).cast::<i32>().read_unaligned());
                s[0] = $dpwssd(s[0], v, b0);
                s[1] = $dpwssd(s[1], v, b1);
              }
            }
          }

          // SAFETY: the block's 16 scales.
          let (d0, d1) = unsafe {
            let d = d.as_ptr().add(blk * NR);
            (_mm256_loadu_ps(d), _mm256_loadu_ps(d.add(8)))
          };
          for ((acc, s), ad) in acc.iter_mut().zip(sum).zip(ad) {
            let da = _mm256_set1_ps(ad[blk]);
            acc[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[0]), _mm256_mul_ps(da, d0), acc[0]);
            acc[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[1]), _mm256_mul_ps(da, d1), acc[1]);
          }
        }

        let mut out = [[0.0; NR]; MR];
        for (out, acc) in out.iter_mut().zip(acc) {
          // SAFETY: 16 floats.
          unsafe {
            _mm256_storeu_ps(out.as_mut_ptr(), acc[0]);
            _mm256_storeu_ps(out.as_mut_ptr().add(8), acc[1]);
          }
        }

        out
      }
    };
  }

  tile_i16!(
    /// `MR` rows of `quantize`d `a` with their scales `ad` times a `pack`ed panel: per 32 of k,
    /// i16 products summed exactly in i32 (AVX-VNNI), then scaled into f32.
    tile_i16,
    "avx2,fma,avxvnni",
    _mm256_dpwssd_avx_epi32
  );
  tile_i16!(
    /// `tile_i16` with AVX512-VNNI's `vpdpwssd` on 256-bit vectors: the same sums.
    tile_i16_evex,
    "avx2,fma,avx512vnni,avx512vl",
    _mm256_dpwssd_epi32
  );

  /// `tile_i16_packed_avx` and `tile_i16_packed_evex` reading prepacked `i8` panels with
  /// in-register `_mm256_cvtepi8_epi16` widening, bit-exact with `tile_i16` / `tile_i16_evex`.
  macro_rules! tile_i16_packed {
    ($(#[$doc:meta])* $name:ident, $features:literal, $dpwssd:ident) => {
      $(#[$doc])*
      #[target_feature(enable = $features)]
      pub fn $name(
        a: [&[i16]; MR],
        ad: [&[f32]; MR],
        q: &[i8],
        d: &[f32],
        k: usize,
      ) -> [[f32; NR]; MR] {
        let a = a.map(|s| &s[..k]);
        let ad = ad.map(|s| &s[..k / 32]);
        let (q, d) = (&q[..k * NR], &d[..k / 32 * NR]);
        let mut acc = [[_mm256_setzero_ps(); 2]; MR];
        for blk in 0..k / 32 {
          let mut sum = [[_mm256_setzero_si256(); 2]; MR];
          for pair in 16 * blk..16 * blk + 16 {
            // SAFETY: 32 i8 (two halves of 16) of the panel's row pair, and two i16 of each row
            // of `a`.
            unsafe {
              let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(q.as_ptr().add(pair * 2 * NR).cast()));
              let b1 =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(q.as_ptr().add(pair * 2 * NR + NR).cast()));
              for (s, a) in sum.iter_mut().zip(a) {
                let v = _mm256_set1_epi32(a.as_ptr().add(2 * pair).cast::<i32>().read_unaligned());
                s[0] = $dpwssd(s[0], v, b0);
                s[1] = $dpwssd(s[1], v, b1);
              }
            }
          }

          // SAFETY: the block's 16 scales.
          let (d0, d1) = unsafe {
            let d = d.as_ptr().add(blk * NR);
            (_mm256_loadu_ps(d), _mm256_loadu_ps(d.add(8)))
          };
          for ((acc, s), ad) in acc.iter_mut().zip(sum).zip(ad) {
            let da = _mm256_set1_ps(ad[blk]);
            acc[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[0]), _mm256_mul_ps(da, d0), acc[0]);
            acc[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[1]), _mm256_mul_ps(da, d1), acc[1]);
          }
        }

        let mut out = [[0.0; NR]; MR];
        for (out, acc) in out.iter_mut().zip(acc) {
          // SAFETY: 16 floats.
          unsafe {
            _mm256_storeu_ps(out.as_mut_ptr(), acc[0]);
            _mm256_storeu_ps(out.as_mut_ptr().add(8), acc[1]);
          }
        }

        out
      }
    };
  }

  tile_i16_packed!(
    /// Prepacked `tile_i16` with AVX-VNNI: widens `i8` pairs in registers.
    tile_i16_packed_avx,
    "avx2,fma,avxvnni",
    _mm256_dpwssd_avx_epi32
  );
  tile_i16_packed!(
    /// Prepacked `tile_i16_evex` with AVX512-VNNI on 256-bit vectors: widens `i8` pairs in
    /// registers.
    tile_i16_packed_evex,
    "avx2,fma,avx512vnni,avx512vl",
    _mm256_dpwssd_epi32
  );

  /// 512-bit AVX512-VNNI + AVX512BW single-panel tile (`MR × 16`) over prepacked `i8` weights,
  /// bit-exact with `tile_i16_avx512` and `tile_i16_evex`.
  #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vl")]
  pub fn tile_i16_packed_avx512(
    a: [&[i16]; MR],
    ad: [&[f32]; MR],
    q: &[i8],
    d: &[f32],
    k: usize,
  ) -> [[f32; NR]; MR] {
    let blocks = k / 32;
    let ap = a.map(|s| s[..k].as_ptr());
    let adp = ad.map(|s| s[..blocks].as_ptr());
    let (qp, dp) = (q[..k * NR].as_ptr(), d[..blocks * NR].as_ptr());
    let mut acc = [_mm512_setzero_ps(); MR];
    for blk in 0..blocks {
      let mut sum = [_mm512_setzero_si512(); MR];
      for pair in 16 * blk..16 * blk + 16 {
        // SAFETY: 32 i8 of the panel's row pair, and two i16 of each row of `a`.
        unsafe {
          let b = _mm512_cvtepi8_epi16(_mm256_loadu_si256(qp.add(pair * 2 * NR).cast()));
          for r in 0..MR {
            let v = _mm512_set1_epi32(ap[r].add(2 * pair).cast::<i32>().read_unaligned());
            sum[r] = _mm512_dpwssd_epi32(sum[r], v, b);
          }
        }
      }
      // SAFETY: the block's 16 scales and `adp[r][blk]` are in bounds (`blk < blocks`).
      unsafe {
        let sd = _mm512_loadu_ps(dp.add(blk * NR));
        for r in 0..MR {
          let da = _mm512_set1_ps(*adp[r].add(blk));
          acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum[r]), _mm512_mul_ps(da, sd), acc[r]);
        }
      }
    }
    let mut out = [[0.0; NR]; MR];
    for (out, acc) in out.iter_mut().zip(acc) {
      // SAFETY: 16 floats.
      unsafe { _mm512_storeu_ps(out.as_mut_ptr(), acc) };
    }
    out
  }

  /// 512-bit AVX512-VNNI + AVX512BW paired 2-panel tile (`MR × 32`) over prepacked `i8` weights,
  /// reusing `a` broadcasts across both panels while staying bit-exact with `tile_i16_avx512_x2`.
  #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx512vl")]
  pub fn tile_i16_packed_avx512_x2(
    a: [&[i16]; MR],
    ad: [&[f32]; MR],
    q0: &[i8],
    d0: &[f32],
    q1: &[i8],
    d1: &[f32],
    k: usize,
  ) -> ([[f32; NR]; MR], [[f32; NR]; MR]) {
    let blocks = k / 32;
    let ap = a.map(|s| s[..k].as_ptr());
    let adp = ad.map(|s| s[..blocks].as_ptr());
    let (q0p, d0p) = (q0[..k * NR].as_ptr(), d0[..blocks * NR].as_ptr());
    let (q1p, d1p) = (q1[..k * NR].as_ptr(), d1[..blocks * NR].as_ptr());
    let mut acc0 = [_mm512_setzero_ps(); MR];
    let mut acc1 = [_mm512_setzero_ps(); MR];
    for blk in 0..blocks {
      let mut sum0 = [_mm512_setzero_si512(); MR];
      let mut sum1 = [_mm512_setzero_si512(); MR];
      for pair in 16 * blk..16 * blk + 16 {
        // SAFETY: 32 i8 per panel row pair, and two i16 of each row of `a`.
        unsafe {
          let b0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(q0p.add(pair * 2 * NR).cast()));
          let b1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(q1p.add(pair * 2 * NR).cast()));
          for r in 0..MR {
            let v = _mm512_set1_epi32(ap[r].add(2 * pair).cast::<i32>().read_unaligned());
            sum0[r] = _mm512_dpwssd_epi32(sum0[r], v, b0);
            sum1[r] = _mm512_dpwssd_epi32(sum1[r], v, b1);
          }
        }
      }
      // SAFETY: 16 scales per panel block and `adp[r][blk]` are in bounds (`blk < blocks`).
      unsafe {
        let sd0 = _mm512_loadu_ps(d0p.add(blk * NR));
        let sd1 = _mm512_loadu_ps(d1p.add(blk * NR));
        for r in 0..MR {
          let da = _mm512_set1_ps(*adp[r].add(blk));
          acc0[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum0[r]), _mm512_mul_ps(da, sd0), acc0[r]);
          acc1[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum1[r]), _mm512_mul_ps(da, sd1), acc1[r]);
        }
      }
    }
    let mut out0 = [[0.0; NR]; MR];
    let mut out1 = [[0.0; NR]; MR];
    for r in 0..MR {
      // SAFETY: 16 floats per row.
      unsafe {
        _mm512_storeu_ps(out0[r].as_mut_ptr(), acc0[r]);
        _mm512_storeu_ps(out1[r].as_mut_ptr(), acc1[r]);
      }
    }
    (out0, out1)
  }

  /// 512-bit AVX512-VNNI single-panel tile (`MR × 16`), bit-exact with `tile_i16_evex`.
  #[target_feature(enable = "avx512f,avx512vnni,avx512vl")]
  pub fn tile_i16_avx512(
    a: [&[i16]; MR],
    ad: [&[f32]; MR],
    q: &[i16],
    d: &[f32],
    k: usize,
  ) -> [[f32; NR]; MR] {
    let blocks = k / 32;
    let ap = a.map(|s| s[..k].as_ptr());
    let adp = ad.map(|s| s[..blocks].as_ptr());
    let (qp, dp) = (q[..k * NR].as_ptr(), d[..blocks * NR].as_ptr());
    let mut acc = [_mm512_setzero_ps(); MR];
    for blk in 0..blocks {
      let mut sum = [_mm512_setzero_si512(); MR];
      for pair in 16 * blk..16 * blk + 16 {
        // SAFETY: 32 i16 of the panel's row pair, and two i16 of each row of `a`.
        unsafe {
          let b = _mm512_loadu_si512(qp.add(pair * 2 * NR).cast());
          for r in 0..MR {
            let v = _mm512_set1_epi32(ap[r].add(2 * pair).cast::<i32>().read_unaligned());
            sum[r] = _mm512_dpwssd_epi32(sum[r], v, b);
          }
        }
      }
      // SAFETY: the block's 16 scales and `adp[r][blk]` are in bounds (`blk < blocks`).
      unsafe {
        let sd = _mm512_loadu_ps(dp.add(blk * NR));
        for r in 0..MR {
          let da = _mm512_set1_ps(*adp[r].add(blk));
          acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum[r]), _mm512_mul_ps(da, sd), acc[r]);
        }
      }
    }
    let mut out = [[0.0; NR]; MR];
    for (out, acc) in out.iter_mut().zip(acc) {
      // SAFETY: 16 floats.
      unsafe { _mm512_storeu_ps(out.as_mut_ptr(), acc) };
    }
    out
  }

  /// 512-bit AVX512-VNNI paired 2-panel tile (`MR × 32`), reusing `a` broadcasts across both
  /// panels while staying bit-exact with `tile_i16_evex`.
  #[target_feature(enable = "avx512f,avx512vnni,avx512vl")]
  pub fn tile_i16_avx512_x2(
    a: [&[i16]; MR],
    ad: [&[f32]; MR],
    q0: &[i16],
    d0: &[f32],
    q1: &[i16],
    d1: &[f32],
    k: usize,
  ) -> ([[f32; NR]; MR], [[f32; NR]; MR]) {
    let blocks = k / 32;
    let ap = a.map(|s| s[..k].as_ptr());
    let adp = ad.map(|s| s[..blocks].as_ptr());
    let (q0p, d0p) = (q0[..k * NR].as_ptr(), d0[..blocks * NR].as_ptr());
    let (q1p, d1p) = (q1[..k * NR].as_ptr(), d1[..blocks * NR].as_ptr());
    let mut acc0 = [_mm512_setzero_ps(); MR];
    let mut acc1 = [_mm512_setzero_ps(); MR];
    for blk in 0..blocks {
      let mut sum0 = [_mm512_setzero_si512(); MR];
      let mut sum1 = [_mm512_setzero_si512(); MR];
      for pair in 16 * blk..16 * blk + 16 {
        // SAFETY: 32 i16 per panel row pair, and two i16 of each row of `a`.
        unsafe {
          let b0 = _mm512_loadu_si512(q0p.add(pair * 2 * NR).cast());
          let b1 = _mm512_loadu_si512(q1p.add(pair * 2 * NR).cast());
          for r in 0..MR {
            let v = _mm512_set1_epi32(ap[r].add(2 * pair).cast::<i32>().read_unaligned());
            sum0[r] = _mm512_dpwssd_epi32(sum0[r], v, b0);
            sum1[r] = _mm512_dpwssd_epi32(sum1[r], v, b1);
          }
        }
      }
      // SAFETY: 16 scales per panel block and `adp[r][blk]` are in bounds (`blk < blocks`).
      unsafe {
        let sd0 = _mm512_loadu_ps(d0p.add(blk * NR));
        let sd1 = _mm512_loadu_ps(d1p.add(blk * NR));
        for r in 0..MR {
          let da = _mm512_set1_ps(*adp[r].add(blk));
          acc0[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum0[r]), _mm512_mul_ps(da, sd0), acc0[r]);
          acc1[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum1[r]), _mm512_mul_ps(da, sd1), acc1[r]);
        }
      }
    }
    let mut out0 = [[0.0; NR]; MR];
    let mut out1 = [[0.0; NR]; MR];
    for r in 0..MR {
      // SAFETY: 16 floats per row.
      unsafe {
        _mm512_storeu_ps(out0[r].as_mut_ptr(), acc0[r]);
        _mm512_storeu_ps(out1[r].as_mut_ptr(), acc1[r]);
      }
    }
    (out0, out1)
  }

  /// AVX2-vectorized packing of a full 16-row panel of `b` `[n][k]` (row stride `ld`) into
  /// `[k][NR]` `f32`, transposing 4 rows × 8 floats (then 4×4 and scalar tail for `rows % 8`)
  /// into contiguous 16-byte stores.
  #[target_feature(enable = "avx2")]
  pub fn panels_f32_avx2(
    b: &[f32],
    ld: usize,
    row0: usize,
    k: usize,
    rows: usize,
    out: &mut [f32],
  ) {
    assert!(rows <= k);
    let out = &mut out[..k * NR];
    let op = out.as_mut_ptr();
    for j0 in (0..NR).step_by(4) {
      let r0 = row0 + j0;
      let bp: [*const f32; 4] = std::array::from_fn(|j| b[(r0 + j) * ld..][..rows].as_ptr());
      let mut kk = 0;
      while kk + 8 <= rows {
        // SAFETY: `bp[j]` holds at least `rows` readable floats (`kk + 8 <= rows`), and `out`
        // holds `k * NR` floats (`rows <= k`, so `(kk + 7) * NR + j0 + 4 <= k * NR`).
        unsafe {
          let v0 = _mm256_loadu_ps(bp[0].add(kk));
          let v1 = _mm256_loadu_ps(bp[1].add(kk));
          let v2 = _mm256_loadu_ps(bp[2].add(kk));
          let v3 = _mm256_loadu_ps(bp[3].add(kk));
          let t0 = _mm256_unpacklo_ps(v0, v1);
          let t1 = _mm256_unpackhi_ps(v0, v1);
          let t2 = _mm256_unpacklo_ps(v2, v3);
          let t3 = _mm256_unpackhi_ps(v2, v3);
          let r0v = _mm256_shuffle_ps::<0x44>(t0, t2);
          let r1v = _mm256_shuffle_ps::<0xEE>(t0, t2);
          let r2v = _mm256_shuffle_ps::<0x44>(t1, t3);
          let r3v = _mm256_shuffle_ps::<0xEE>(t1, t3);
          let base = op.add(kk * NR + j0);
          _mm_storeu_ps(base, _mm256_castps256_ps128(r0v));
          _mm_storeu_ps(base.add(NR), _mm256_castps256_ps128(r1v));
          _mm_storeu_ps(base.add(2 * NR), _mm256_castps256_ps128(r2v));
          _mm_storeu_ps(base.add(3 * NR), _mm256_castps256_ps128(r3v));
          _mm_storeu_ps(base.add(4 * NR), _mm256_extractf128_ps::<1>(r0v));
          _mm_storeu_ps(base.add(5 * NR), _mm256_extractf128_ps::<1>(r1v));
          _mm_storeu_ps(base.add(6 * NR), _mm256_extractf128_ps::<1>(r2v));
          _mm_storeu_ps(base.add(7 * NR), _mm256_extractf128_ps::<1>(r3v));
        }
        kk += 8;
      }
      if kk + 4 <= rows {
        // SAFETY: `bp[j]` holds at least `rows` readable floats (`kk + 4 <= rows`), and `out`
        // holds `k * NR` floats (`rows <= k`, so `(kk + 3) * NR + j0 + 4 <= k * NR`).
        unsafe {
          let v0 = _mm_loadu_ps(bp[0].add(kk));
          let v1 = _mm_loadu_ps(bp[1].add(kk));
          let v2 = _mm_loadu_ps(bp[2].add(kk));
          let v3 = _mm_loadu_ps(bp[3].add(kk));
          let t0 = _mm_unpacklo_ps(v0, v1);
          let t1 = _mm_unpackhi_ps(v0, v1);
          let t2 = _mm_unpacklo_ps(v2, v3);
          let t3 = _mm_unpackhi_ps(v2, v3);
          let base = op.add(kk * NR + j0);
          _mm_storeu_ps(base, _mm_movelh_ps(t0, t2));
          _mm_storeu_ps(base.add(NR), _mm_movehl_ps(t2, t0));
          _mm_storeu_ps(base.add(2 * NR), _mm_movelh_ps(t1, t3));
          _mm_storeu_ps(base.add(3 * NR), _mm_movehl_ps(t3, t1));
        }
        kk += 4;
      }
      while kk < rows {
        // SAFETY: `kk < rows <= k` and `j0 + j < NR`.
        unsafe {
          for (j, &p) in bp.iter().enumerate() {
            *op.add(kk * NR + j0 + j) = *p.add(kk);
          }
        }
        kk += 1;
      }
    }
    if rows < k {
      out[rows * NR..].fill(0.0);
    }
  }

  /// 512-bit AVX-512F single-panel f32 tile (`MR × 16`), bit-exact with `tile`.
  #[target_feature(enable = "avx512f")]
  pub fn tile_f32_avx512(a: [&[f32]; MR], b: &[f32], k: usize) -> [[f32; NR]; MR] {
    let a = a.map(|a| a[..k].as_ptr());
    let b = &b[..k * NR];
    let mut acc = [_mm512_setzero_ps(); MR];
    for kk in 0..k {
      // SAFETY: 16 floats of row kk of the panel, and element kk of each row of `a`.
      unsafe {
        let bv = _mm512_loadu_ps(b.as_ptr().add(kk * NR));
        for r in 0..MR {
          let v = _mm512_set1_ps(*a[r].add(kk));
          acc[r] = _mm512_fmadd_ps(v, bv, acc[r]);
        }
      }
    }
    let mut out = [[0.0; NR]; MR];
    for r in 0..MR {
      // SAFETY: 16 floats per row.
      unsafe { _mm512_storeu_ps(out[r].as_mut_ptr(), acc[r]) };
    }
    out
  }

  /// 512-bit AVX-512F paired 2-panel f32 tile (`MR × 32`), bit-exact with `tile`.
  #[target_feature(enable = "avx512f")]
  pub fn tile_f32_avx512_x2(
    a: [&[f32]; MR],
    b0: &[f32],
    b1: &[f32],
    k: usize,
  ) -> ([[f32; NR]; MR], [[f32; NR]; MR]) {
    let a = a.map(|a| a[..k].as_ptr());
    let (b0, b1) = (&b0[..k * NR], &b1[..k * NR]);
    let mut acc0 = [_mm512_setzero_ps(); MR];
    let mut acc1 = [_mm512_setzero_ps(); MR];
    for kk in 0..k {
      // SAFETY: 16 floats per panel row kk, and element kk of each row of `a`.
      unsafe {
        let bv0 = _mm512_loadu_ps(b0.as_ptr().add(kk * NR));
        let bv1 = _mm512_loadu_ps(b1.as_ptr().add(kk * NR));
        for r in 0..MR {
          let v = _mm512_set1_ps(*a[r].add(kk));
          acc0[r] = _mm512_fmadd_ps(v, bv0, acc0[r]);
          acc1[r] = _mm512_fmadd_ps(v, bv1, acc1[r]);
        }
      }
    }
    let mut out0 = [[0.0; NR]; MR];
    let mut out1 = [[0.0; NR]; MR];
    for r in 0..MR {
      // SAFETY: 16 floats per row.
      unsafe {
        _mm512_storeu_ps(out0[r].as_mut_ptr(), acc0[r]);
        _mm512_storeu_ps(out1[r].as_mut_ptr(), acc1[r]);
      }
    }
    (out0, out1)
  }

  #[target_feature(enable = "avx2,fma")]
  pub fn tile(a: [&[f32]; MR], b: &[f32], k: usize) -> [[f32; NR]; MR] {
    let (a, b) = (a.map(|a| a[..k].as_ptr()), &b[..k * NR]);
    let mut acc = [[_mm256_setzero_ps(); 2]; MR];
    for kk in 0..k {
      // SAFETY: 16 floats of row kk of the panel, and element kk of each row of `a`.
      unsafe {
        let b0 = _mm256_loadu_ps(b.as_ptr().add(kk * NR));
        let b1 = _mm256_loadu_ps(b.as_ptr().add(kk * NR + 8));
        for (acc, a) in acc.iter_mut().zip(a) {
          let v = _mm256_broadcast_ss(&*a.add(kk));
          acc[0] = _mm256_fmadd_ps(v, b0, acc[0]);
          acc[1] = _mm256_fmadd_ps(v, b1, acc[1]);
        }
      }
    }

    let mut out = [[0.0; NR]; MR];
    for (out, acc) in out.iter_mut().zip(acc) {
      // SAFETY: 16 floats.
      unsafe {
        _mm256_storeu_ps(out.as_mut_ptr(), acc[0]);
        _mm256_storeu_ps(out.as_mut_ptr().add(8), acc[1]);
      }
    }

    out
  }
}

#[cfg(target_arch = "aarch64")]
mod neon {
  use std::arch::aarch64::*;
  use std::sync::OnceLock;

  use super::{MR, NR, Q8};

  pub const DOT_MR: usize = 2;
  pub const DOT_NR: usize = 16;
  pub const F16_MR: usize = 6;
  pub const F16_NR: usize = 24;

  /// Whether this CPU supports ARMv8.2 `dotprod` (`sdot`), unless `WAVO_KERNELS=portable`.
  pub fn dotprod() -> bool {
    static DOTPROD: OnceLock<bool> = OnceLock::new();
    *DOTPROD.get_or_init(|| {
      !crate::cpu::portable_forced() && std::arch::is_aarch64_feature_detected!("dotprod")
    })
  }

  /// Whether this CPU supports ARMv8.2 `fp16` vector arithmetic, unless `WAVO_KERNELS=portable`.
  pub fn fp16() -> bool {
    static FP16: OnceLock<bool> = OnceLock::new();
    *FP16.get_or_init(|| {
      !crate::cpu::portable_forced() && std::arch::is_aarch64_feature_detected!("fp16")
    })
  }

  /// Converts `src` f32 values to raw f16 bits in `dst`, returning `false` if any input is
  /// non-finite or `>= 128.0` (so per-32 f16 accumulation stays safely inside binary16 range).
  ///
  /// # Safety
  /// Requires ARMv8.2 `fp16`.
  #[target_feature(enable = "fp16")]
  pub unsafe fn f32_to_f16_checked(src: &[f32], dst: &mut [u16]) -> bool {
    let max_limit = 128.0f32.to_bits();
    // SAFETY: `src` and `dst` have equal length (multiple of 32 for `F16` GEMM) and CPU has `fp16`.
    let max_bits = unsafe {
      let mut mv = vdupq_n_u32(0);
      let mask = vdupq_n_u32(0x7fff_ffff);
      let sp = src.as_ptr();
      let dp = dst.as_mut_ptr();
      for i in (0..src.len()).step_by(8) {
        let v0 = vld1q_f32(sp.add(i));
        let v1 = vld1q_f32(sp.add(i + 4));
        mv = vmaxq_u32(mv, vandq_u32(vreinterpretq_u32_f32(v0), mask));
        mv = vmaxq_u32(mv, vandq_u32(vreinterpretq_u32_f32(v1), mask));
        let h: uint16x8_t;
        std::arch::asm!(
          "fcvtn {h:v}.4h, {v0:v}.4s",
          "fcvtn2 {h:v}.8h, {v1:v}.4s",
          h = out(vreg) h,
          v0 = in(vreg) v0,
          v1 = in(vreg) v1,
          options(pure, nomem, nostack),
        );
        vst1q_u16(dp.add(i), h);
      }
      vmaxvq_u32(mv)
    };
    max_bits < max_limit
  }

  /// Transposes an 8×8 block of `u16` rows into 8 columns.
  ///
  /// # Safety
  /// Requires NEON (mandatory on `aarch64`).
  #[inline(always)]
  unsafe fn transpose_8x8_u16(r: [uint16x8_t; 8]) -> [uint16x8_t; 8] {
    // SAFETY: NEON intrinsics are always available on aarch64.
    unsafe {
      let a01 = vtrnq_u16(r[0], r[1]);
      let a23 = vtrnq_u16(r[2], r[3]);
      let a45 = vtrnq_u16(r[4], r[5]);
      let a67 = vtrnq_u16(r[6], r[7]);
      let b0 = vtrnq_u32(vreinterpretq_u32_u16(a01.0), vreinterpretq_u32_u16(a23.0));
      let b1 = vtrnq_u32(vreinterpretq_u32_u16(a01.1), vreinterpretq_u32_u16(a23.1));
      let b2 = vtrnq_u32(vreinterpretq_u32_u16(a45.0), vreinterpretq_u32_u16(a67.0));
      let b3 = vtrnq_u32(vreinterpretq_u32_u16(a45.1), vreinterpretq_u32_u16(a67.1));
      [
        vreinterpretq_u16_u64(vcombine_u64(
          vget_low_u64(vreinterpretq_u64_u32(b0.0)),
          vget_low_u64(vreinterpretq_u64_u32(b2.0)),
        )),
        vreinterpretq_u16_u64(vcombine_u64(
          vget_low_u64(vreinterpretq_u64_u32(b1.0)),
          vget_low_u64(vreinterpretq_u64_u32(b3.0)),
        )),
        vreinterpretq_u16_u64(vcombine_u64(
          vget_low_u64(vreinterpretq_u64_u32(b0.1)),
          vget_low_u64(vreinterpretq_u64_u32(b2.1)),
        )),
        vreinterpretq_u16_u64(vcombine_u64(
          vget_low_u64(vreinterpretq_u64_u32(b1.1)),
          vget_low_u64(vreinterpretq_u64_u32(b3.1)),
        )),
        vreinterpretq_u16_u64(vcombine_u64(
          vget_high_u64(vreinterpretq_u64_u32(b0.0)),
          vget_high_u64(vreinterpretq_u64_u32(b2.0)),
        )),
        vreinterpretq_u16_u64(vcombine_u64(
          vget_high_u64(vreinterpretq_u64_u32(b1.0)),
          vget_high_u64(vreinterpretq_u64_u32(b3.0)),
        )),
        vreinterpretq_u16_u64(vcombine_u64(
          vget_high_u64(vreinterpretq_u64_u32(b0.1)),
          vget_high_u64(vreinterpretq_u64_u32(b2.1)),
        )),
        vreinterpretq_u16_u64(vcombine_u64(
          vget_high_u64(vreinterpretq_u64_u32(b1.1)),
          vget_high_u64(vreinterpretq_u64_u32(b3.1)),
        )),
      ]
    }
  }

  /// Packs 24 rows of `F16` weights into `[k][24]` raw f16 bits using three NEON 8×8 `u16`
  /// transposes.
  pub fn pack_f16_24(w: &[half::f16], n: usize, k: usize, p: usize, out: &mut [u16]) {
    let row0 = F16_NR * p;
    if row0 + F16_NR <= n && k.is_multiple_of(8) {
      let wp_base: *const u16 = w.as_ptr().cast();
      let op = out.as_mut_ptr();
      // SAFETY: full 24-row panel is in bounds and `k` is a multiple of 8.
      unsafe {
        for j0 in (0..F16_NR).step_by(8) {
          let rp: [*const u16; 8] = std::array::from_fn(|j| wp_base.add((row0 + j0 + j) * k));
          for kk in (0..k).step_by(8) {
            let r: [uint16x8_t; 8] = std::array::from_fn(|j| vld1q_u16(rp[j].add(kk)));
            let cols = transpose_8x8_u16(r);
            let base = op.add(kk * F16_NR + j0);
            for (c_i, col) in cols.into_iter().enumerate() {
              vst1q_u16(base.add(c_i * F16_NR), col);
            }
          }
        }
      }
      return;
    }
    for j in 0..F16_NR {
      let row = row0 + j;
      if row >= n {
        out.iter_mut().skip(j).step_by(F16_NR).for_each(|v| *v = 0);
        continue;
      }
      for (src, dst) in w[row * k..][..k].iter().zip(out.as_chunks_mut::<F16_NR>().0) {
        dst[j] = src.to_bits();
      }
    }
  }

  /// `6 × 24` `fp16` tile accumulating in `f16` per 32-element block and flushing into `f32`.
  /// Uses inline `asm!` with indexed `fmla.8h` (`a` vectors pinned in `v0..v5`) because
  /// `stdarch_neon_f16` is unstable on Rust 1.100.
  ///
  /// # Safety
  /// Requires ARMv8.2 `fp16`.
  #[target_feature(enable = "fp16")]
  pub unsafe fn tile_f16_6x24_f32(
    a: [&[u16]; F16_MR],
    b: &[u16],
    k: usize,
  ) -> [[f32; F16_NR]; F16_MR] {
    let ap: [*const u16; F16_MR] = std::array::from_fn(|r| a[r][..k].as_ptr());
    let bp: *const u16 = b[..k * F16_NR].as_ptr();
    // SAFETY: `a` rows have `k` elements, `b` has `k * F16_NR` elements, `k` is a multiple of 32,
    // and CPU has `fp16`.
    unsafe {
      let mut acc = [[0.0f32; F16_NR]; F16_MR];
      for blk in (0..k).step_by(32) {
        let mut h = [[vdupq_n_u16(0); 3]; F16_MR];
        let mut bp_cur = bp.add(blk * F16_NR);
        for s in 0..4 {
          let off = blk + s * 8;
          let a0 = vld1q_u16(ap[0].add(off));
          let a1 = vld1q_u16(ap[1].add(off));
          let a2 = vld1q_u16(ap[2].add(off));
          let a3 = vld1q_u16(ap[3].add(off));
          let a4 = vld1q_u16(ap[4].add(off));
          let a5 = vld1q_u16(ap[5].add(off));
          macro_rules! kstep {
            ($lane:literal) => {
              concat!(
                "ldp q6, q7, [{bp}]\n",
                "ldr q8, [{bp}, #32]\n",
                "add {bp}, {bp}, #48\n",
                "fmla v9.8h,  v6.8h, v0.h[",
                $lane,
                "]\n",
                "fmla v10.8h, v7.8h, v0.h[",
                $lane,
                "]\n",
                "fmla v11.8h, v8.8h, v0.h[",
                $lane,
                "]\n",
                "fmla v12.8h, v6.8h, v1.h[",
                $lane,
                "]\n",
                "fmla v13.8h, v7.8h, v1.h[",
                $lane,
                "]\n",
                "fmla v14.8h, v8.8h, v1.h[",
                $lane,
                "]\n",
                "fmla v15.8h, v6.8h, v2.h[",
                $lane,
                "]\n",
                "fmla v16.8h, v7.8h, v2.h[",
                $lane,
                "]\n",
                "fmla v17.8h, v8.8h, v2.h[",
                $lane,
                "]\n",
                "fmla v18.8h, v6.8h, v3.h[",
                $lane,
                "]\n",
                "fmla v19.8h, v7.8h, v3.h[",
                $lane,
                "]\n",
                "fmla v20.8h, v8.8h, v3.h[",
                $lane,
                "]\n",
                "fmla v21.8h, v6.8h, v4.h[",
                $lane,
                "]\n",
                "fmla v22.8h, v7.8h, v4.h[",
                $lane,
                "]\n",
                "fmla v23.8h, v8.8h, v4.h[",
                $lane,
                "]\n",
                "fmla v24.8h, v6.8h, v5.h[",
                $lane,
                "]\n",
                "fmla v25.8h, v7.8h, v5.h[",
                $lane,
                "]\n",
                "fmla v26.8h, v8.8h, v5.h[",
                $lane,
                "]\n",
              )
            };
          }
          std::arch::asm!(
            kstep!("0"),
            kstep!("1"),
            kstep!("2"),
            kstep!("3"),
            kstep!("4"),
            kstep!("5"),
            kstep!("6"),
            kstep!("7"),
            bp = inout(reg) bp_cur,
            in("v0") a0, in("v1") a1, in("v2") a2,
            in("v3") a3, in("v4") a4, in("v5") a5,
            out("v6") _, out("v7") _, out("v8") _,
            inout("v9") h[0][0], inout("v10") h[0][1], inout("v11") h[0][2],
            inout("v12") h[1][0], inout("v13") h[1][1], inout("v14") h[1][2],
            inout("v15") h[2][0], inout("v16") h[2][1], inout("v17") h[2][2],
            inout("v18") h[3][0], inout("v19") h[3][1], inout("v20") h[3][2],
            inout("v21") h[4][0], inout("v22") h[4][1], inout("v23") h[4][2],
            inout("v24") h[5][0], inout("v25") h[5][1], inout("v26") h[5][2],
            options(readonly, nostack, preserves_flags),
          );
        }
        for r in 0..F16_MR {
          let dst = acc[r].as_mut_ptr();
          for c in 0..3 {
            let lo: float32x4_t;
            let hi: float32x4_t;
            std::arch::asm!(
              "fcvtl {lo:v}.4s, {h:v}.4h",
              "fcvtl2 {hi:v}.4s, {h:v}.8h",
              lo = out(vreg) lo,
              hi = out(vreg) hi,
              h = in(vreg) h[r][c],
              options(pure, nomem, nostack),
            );
            let p0 = dst.add(8 * c);
            let p1 = p0.add(4);
            vst1q_f32(p0, vaddq_f32(vld1q_f32(p0), lo));
            vst1q_f32(p1, vaddq_f32(vld1q_f32(p1), hi));
          }
        }
      }
      acc
    }
  }

  /// Quantizes `x` per 32 values to signed `i16` in `[-32639, 32639]` split bias-free as
  /// `q = hi * 256 + lo` with `hi in [-127, 127]` and `lo in [-128, 127]`:
  /// `lo = (q as u8) as i8`, `hi = ((q + 128) >> 8) as i8`. Exact with two `sdot` calls and no
  /// weight-sum correction term.
  pub fn quantize_i16(x: &[f32], ah: &mut [i8], al: &mut [i8], ad: &mut [f32]) {
    // SAFETY: NEON (including `vcvtnq_s32_f32`, `vuzp1q_s8`, `vshrn_n_s16`) is mandatory on
    // aarch64; chunks are 32 floats wide matching `ah`, `al`, and `ad`.
    unsafe {
      let c128 = vdupq_n_s16(128);
      let lo_lim = vdupq_n_s16(-32639);
      let hi_lim = vdupq_n_s16(32639);
      for (((xc, hc), lc), d) in x
        .as_chunks::<32>()
        .0
        .iter()
        .zip(ah.as_chunks_mut::<32>().0)
        .zip(al.as_chunks_mut::<32>().0)
        .zip(ad)
      {
        let xp = xc.as_ptr();
        let v: [float32x4_t; 8] = std::array::from_fn(|i| vld1q_f32(xp.add(4 * i)));
        let m0 = vmaxq_f32(
          vmaxq_f32(vabsq_f32(v[0]), vabsq_f32(v[1])),
          vmaxq_f32(vabsq_f32(v[2]), vabsq_f32(v[3])),
        );
        let m1 = vmaxq_f32(
          vmaxq_f32(vabsq_f32(v[4]), vabsq_f32(v[5])),
          vmaxq_f32(vabsq_f32(v[6]), vabsq_f32(v[7])),
        );
        let max = vmaxvq_f32(vmaxq_f32(m0, m1));
        *d = max / 32639.0;
        let id = if max > 0.0 { 32639.0 / max } else { 0.0 };
        let vid = vdupq_n_f32(id);
        for half in 0..2 {
          let i0 = vcvtnq_s32_f32(vmulq_f32(v[4 * half], vid));
          let i1 = vcvtnq_s32_f32(vmulq_f32(v[4 * half + 1], vid));
          let i2 = vcvtnq_s32_f32(vmulq_f32(v[4 * half + 2], vid));
          let i3 = vcvtnq_s32_f32(vmulq_f32(v[4 * half + 3], vid));
          let q0 = vminq_s16(vmaxq_s16(vcombine_s16(vmovn_s32(i0), vmovn_s32(i1)), lo_lim), hi_lim);
          let q1 = vminq_s16(vmaxq_s16(vcombine_s16(vmovn_s32(i2), vmovn_s32(i3)), lo_lim), hi_lim);
          let lo = vuzp1q_s8(vreinterpretq_s8_s16(q0), vreinterpretq_s8_s16(q1));
          let hi = vcombine_s8(
            vshrn_n_s16::<8>(vaddq_s16(q0, c128)),
            vshrn_n_s16::<8>(vaddq_s16(q1, c128)),
          );
          vst1q_s8(hc.as_mut_ptr().add(16 * half), hi);
          vst1q_s8(lc.as_mut_ptr().add(16 * half), lo);
        }
      }
    }
  }

  /// Transposes a 4×4 block of `u32` rows into 4 columns.
  ///
  /// # Safety
  /// Requires NEON (mandatory on `aarch64`).
  #[inline(always)]
  unsafe fn transpose_4x4_u32(r: [uint32x4_t; 4]) -> [uint32x4_t; 4] {
    // SAFETY: NEON intrinsics are always available on aarch64.
    unsafe {
      let t01 = vtrnq_u32(r[0], r[1]);
      let t23 = vtrnq_u32(r[2], r[3]);
      [
        vreinterpretq_u32_u64(vcombine_u64(
          vget_low_u64(vreinterpretq_u64_u32(t01.0)),
          vget_low_u64(vreinterpretq_u64_u32(t23.0)),
        )),
        vreinterpretq_u32_u64(vcombine_u64(
          vget_low_u64(vreinterpretq_u64_u32(t01.1)),
          vget_low_u64(vreinterpretq_u64_u32(t23.1)),
        )),
        vreinterpretq_u32_u64(vcombine_u64(
          vget_high_u64(vreinterpretq_u64_u32(t01.0)),
          vget_high_u64(vreinterpretq_u64_u32(t23.0)),
        )),
        vreinterpretq_u32_u64(vcombine_u64(
          vget_high_u64(vreinterpretq_u64_u32(t01.1)),
          vget_high_u64(vreinterpretq_u64_u32(t23.1)),
        )),
      ]
    }
  }

  /// Stores `M` rows of 4 NEON `float32x4_t` accumulators into `[[f32; 16]; M]`.
  ///
  /// # Safety
  /// Requires NEON (mandatory on `aarch64`).
  #[inline(always)]
  unsafe fn store_f32x4_rows<const M: usize>(acc: [[float32x4_t; 4]; M]) -> [[f32; 16]; M] {
    let mut out = [[0.0f32; 16]; M];
    for (row, acc) in out.iter_mut().zip(acc) {
      for (c, v) in acc.into_iter().enumerate() {
        // SAFETY: 4 floats per chunk, 16 floats per row.
        unsafe { vst1q_f32(row.as_mut_ptr().add(4 * c), v) };
      }
    }
    out
  }

  /// Packs 16 rows of `Q8_0` panel `p` into `[blk][sub: 0..8][row_half: 0..4][4 rows × 4 k] i8`
  /// and `[blk][16] f32` scales, zeroing rows `>= n`.
  pub fn pack_q8_i8_16(w: &Q8, n: usize, p: usize, pq: &mut [i8], pd: &mut [f32]) {
    let k = w.k;
    let blocks = k / 32;
    let row0 = DOT_NR * p;
    if row0 + DOT_NR <= n {
      // SAFETY: full 16-row panel is in bounds and `k` is a multiple of 32.
      unsafe {
        let pqp = pq.as_mut_ptr();
        for j0 in (0..DOT_NR).step_by(4) {
          let r0 = row0 + j0;
          let wp = [0, 1, 2, 3].map(|j| w.q.as_ptr().add((r0 + j) * k));
          let dst_off = j0 * 4;
          for blk in 0..blocks {
            for half in 0..2 {
              let kk = blk * 32 + half * 16;
              let rows = [0, 1, 2, 3].map(|j| vreinterpretq_u32_s8(vld1q_s8(wp[j].add(kk))));
              let cols = transpose_4x4_u32(rows);
              let base = pqp.add(blk * (32 * DOT_NR) + half * (16 * DOT_NR) + dst_off);
              for (c_i, col) in cols.into_iter().enumerate() {
                vst1q_u8(base.add(c_i * 4 * DOT_NR).cast(), vreinterpretq_u8_u32(col));
              }
            }
          }
          super::pack_scales_4::<DOT_NR>(w, r0, j0, pd);
        }
      }
      return;
    }
    for j in 0..DOT_NR {
      let row = row0 + j;
      let rh = j / 4;
      let rl = j % 4;
      let valid = row < n;
      for blk in 0..blocks {
        for sub in 0..8 {
          let dst = &mut pq[blk * (32 * DOT_NR) + sub * (4 * DOT_NR) + rh * 16 + rl * 4..][..4];
          if valid {
            dst.copy_from_slice(&w.q[row * k + blk * 32 + sub * 4..][..4]);
          } else {
            dst.fill(0);
          }
        }
        pd[blk * DOT_NR + j] = if valid { w.d[row * blocks + blk] } else { 0.0 };
      }
    }
  }

  /// `2 × 16` exact `i16 × i8` tile using two `sdot` instructions per 4-element `k` step:
  /// `sum = (dot(hi, w) << 8) + dot(lo, w)`.
  ///
  /// # Safety
  /// Requires ARMv8.2 `dotprod`.
  #[target_feature(enable = "dotprod")]
  pub unsafe fn tile_i16_2x16(
    ah: [&[i8]; DOT_MR],
    al: [&[i8]; DOT_MR],
    ad: [&[f32]; DOT_MR],
    pq: &[i8],
    pd: &[f32],
    k: usize,
  ) -> [[f32; DOT_NR]; DOT_MR] {
    let blocks = k / 32;
    let ahp = ah.map(|s| s[..k].as_ptr());
    let alp = al.map(|s| s[..k].as_ptr());
    let adp = ad.map(|s| s[..blocks].as_ptr());
    let (pqp, pdp) = (pq[..k * DOT_NR].as_ptr(), pd[..blocks * DOT_NR].as_ptr());
    // SAFETY: pointer bounds match `k`, `blocks`, and `DOT_NR` checked above.
    unsafe {
      let mut acc = [[vdupq_n_f32(0.0); 4]; DOT_MR];
      for blk in 0..blocks {
        let mut sh = [[vdupq_n_s32(0); 4]; DOT_MR];
        let mut sl = [[vdupq_n_s32(0); 4]; DOT_MR];
        let mut bp = pqp.add(blk * (32 * DOT_NR));
        for half in 0..2 {
          let off = blk * 32 + half * 16;
          let a0h = vld1q_s8(ahp[0].add(off));
          let a1h = vld1q_s8(ahp[1].add(off));
          let a0l = vld1q_s8(alp[0].add(off));
          let a1l = vld1q_s8(alp[1].add(off));
          macro_rules! kstep {
            ($lane:literal) => {
              concat!(
                "ldp q4, q5, [{bp}]\n",
                "ldp q6, q7, [{bp}, #32]\n",
                "add {bp}, {bp}, #64\n",
                "sdot v8.4s,  v4.16b, v0.4b[",
                $lane,
                "]\n",
                "sdot v9.4s,  v5.16b, v0.4b[",
                $lane,
                "]\n",
                "sdot v10.4s, v6.16b, v0.4b[",
                $lane,
                "]\n",
                "sdot v11.4s, v7.16b, v0.4b[",
                $lane,
                "]\n",
                "sdot v12.4s, v4.16b, v1.4b[",
                $lane,
                "]\n",
                "sdot v13.4s, v5.16b, v1.4b[",
                $lane,
                "]\n",
                "sdot v14.4s, v6.16b, v1.4b[",
                $lane,
                "]\n",
                "sdot v15.4s, v7.16b, v1.4b[",
                $lane,
                "]\n",
                "sdot v16.4s, v4.16b, v2.4b[",
                $lane,
                "]\n",
                "sdot v17.4s, v5.16b, v2.4b[",
                $lane,
                "]\n",
                "sdot v18.4s, v6.16b, v2.4b[",
                $lane,
                "]\n",
                "sdot v19.4s, v7.16b, v2.4b[",
                $lane,
                "]\n",
                "sdot v20.4s, v4.16b, v3.4b[",
                $lane,
                "]\n",
                "sdot v21.4s, v5.16b, v3.4b[",
                $lane,
                "]\n",
                "sdot v22.4s, v6.16b, v3.4b[",
                $lane,
                "]\n",
                "sdot v23.4s, v7.16b, v3.4b[",
                $lane,
                "]\n",
              )
            };
          }
          std::arch::asm!(
            kstep!("0"),
            kstep!("1"),
            kstep!("2"),
            kstep!("3"),
            bp = inout(reg) bp,
            in("v0") a0h, in("v1") a1h, in("v2") a0l, in("v3") a1l,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            inout("v8") sh[0][0], inout("v9") sh[0][1],
            inout("v10") sh[0][2], inout("v11") sh[0][3],
            inout("v12") sh[1][0], inout("v13") sh[1][1],
            inout("v14") sh[1][2], inout("v15") sh[1][3],
            inout("v16") sl[0][0], inout("v17") sl[0][1],
            inout("v18") sl[0][2], inout("v19") sl[0][3],
            inout("v20") sl[1][0], inout("v21") sl[1][1],
            inout("v22") sl[1][2], inout("v23") sl[1][3],
            options(readonly, nostack, preserves_flags),
          );
        }
        let d0 = vld1q_f32(pdp.add(blk * DOT_NR));
        let d1 = vld1q_f32(pdp.add(blk * DOT_NR + 4));
        let d2 = vld1q_f32(pdp.add(blk * DOT_NR + 8));
        let d3 = vld1q_f32(pdp.add(blk * DOT_NR + 12));
        for r in 0..DOT_MR {
          let da = vdupq_n_f32(*adp[r].add(blk));
          let s0 = vaddq_s32(vshlq_n_s32::<8>(sh[r][0]), sl[r][0]);
          let s1 = vaddq_s32(vshlq_n_s32::<8>(sh[r][1]), sl[r][1]);
          let s2 = vaddq_s32(vshlq_n_s32::<8>(sh[r][2]), sl[r][2]);
          let s3 = vaddq_s32(vshlq_n_s32::<8>(sh[r][3]), sl[r][3]);
          acc[r][0] = vfmaq_f32(acc[r][0], vcvtq_f32_s32(s0), vmulq_f32(da, d0));
          acc[r][1] = vfmaq_f32(acc[r][1], vcvtq_f32_s32(s1), vmulq_f32(da, d1));
          acc[r][2] = vfmaq_f32(acc[r][2], vcvtq_f32_s32(s2), vmulq_f32(da, d2));
          acc[r][3] = vfmaq_f32(acc[r][3], vcvtq_f32_s32(s3), vmulq_f32(da, d3));
        }
      }
      store_f32x4_rows(acc)
    }
  }

  pub fn tile(a: [&[f32]; MR], b: &[f32], k: usize) -> [[f32; NR]; MR] {
    let (a, b) = (a.map(|a| a[..k].as_ptr()), &b[..k * NR]);
    // SAFETY: NEON is part of aarch64; the loads read 16 floats of row kk of the panel and element
    // kk of each row of `a`.
    unsafe {
      let mut acc = [[vdupq_n_f32(0.0); 4]; MR];
      for kk in 0..k {
        let p = b.as_ptr().add(kk * NR);
        let bv = [vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))];
        for (acc, a) in acc.iter_mut().zip(a) {
          let v = vld1q_dup_f32(a.add(kk));
          for (c, b) in acc.iter_mut().zip(bv) {
            *c = vfmaq_f32(*c, b, v);
          }
        }
      }

      store_f32x4_rows(acc)
    }
  }
}

#[cfg(test)]
mod tests {
  use half::f16;

  use crate::gguf::{Gguf, Type};
  use crate::gpu::Epilogue;

  fn naive(a: &[f32], w: &[f32], k: usize) -> Vec<f32> {
    a.chunks_exact(k).flat_map(|a| w.chunks_exact(k).map(|w| crate::cpu::dot(a, w))).collect()
  }

  #[test]
  fn gemm_matches_dot() {
    // 40 rows of 64: two and a half panels; 13 rows of a: two tiles and a short one.
    let (k, n, m) = (64, 40, 13);
    let v: Vec<f32> = (0..n * k).map(|i| (i * 7919 % 31) as f32 / 8.0 - 15.0 / 8.0).collect();
    let mut q8 = Vec::new();
    for b in v.as_chunks::<32>().0 {
      q8.extend(f16::from_f32(0.125).to_le_bytes());
      q8.extend(b.map(|v| (v * 8.0) as i8 as u8));
    }

    let f32s: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let f16s: Vec<u8> = v.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();
    let a: Vec<f32> = (0..m * k).map(|i| (i * 31 % 17) as f32 / 8.0 - 1.0).collect();
    let bias: Vec<f32> = (0..n).map(|i| i as f32 / 4.0).collect();
    let want = naive(&a, &v, k);
    for (ty, bytes) in [(Type::F32, f32s), (Type::F16, f16s), (Type::Q8_0, q8)] {
      let g = Gguf::with_tensors(&[("w", &[k, n], ty, &bytes)]);
      let l = super::Linear::new(&[g.tensor("w", &[k, n]).unwrap()], bias.clone()).unwrap();
      let mut c = vec![1.0; m * n];
      super::gemm(&a, &l, &mut c, m, Epilogue::Residual(0.5));
      for (i, (c, w)) in c.iter().zip(&want).enumerate() {
        let want = 1.0 + 0.5 * (w + bias[i % n]);
        assert!((c - want).abs() <= 1e-4 * want.abs().max(1.0), "{ty:?} {i}: {c} vs {want}");
      }
    }

    // Reuse F16 thread-local scratch across a wider then narrower `k`.
    for k2 in [128usize, 64] {
      let v2: Vec<f32> = (0..n * k2).map(|i| (i * 101 % 23) as f32 / 8.0 - 1.0).collect();
      let f16_2: Vec<u8> = v2.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();
      let a2: Vec<f32> = (0..m * k2).map(|i| (i * 29 % 13) as f32 / 8.0 - 0.5).collect();
      let g = Gguf::with_tensors(&[("w", &[k2, n], Type::F16, &f16_2)]);
      let l = super::Linear::new(&[g.tensor("w", &[k2, n]).unwrap()], vec![]).unwrap();
      let mut c = vec![0.0; m * n];
      super::gemm(&a2, &l, &mut c, m, Epilogue::Bias);
      for (i, (c, w)) in c.iter().zip(naive(&a2, &v2, k2)).enumerate() {
        assert!((c - w).abs() <= 1e-4 * w.abs().max(1.0), "F16 k={k2} {i}: {c} vs {w}");
      }
    }
  }

  #[test]
  fn halves_round_as_f16() {
    // Normal and subnormal halves, both signs, below the f16 maximum.
    for b in (0x3000_0000..0x4770_0000u32).step_by(4093) {
      for x in [f32::from_bits(b), -f32::from_bits(b)] {
        assert_eq!(super::to_half(x), f16::from_f32(x).to_f32(), "{x:e}");
      }
    }
  }

  #[test]
  fn gemv_matches_dot() {
    // 70 rows of 96: Q8_0 and F32 weights, an output block and a short one.
    let (k, n) = (96, 70);
    let v: Vec<f32> = (0..n * k).map(|i| (i * 7919 % 31) as f32 / 8.0 - 15.0 / 8.0).collect();
    let mut q8 = Vec::new();
    for b in v.as_chunks::<32>().0 {
      q8.extend(f16::from_f32(0.125).to_le_bytes());
      q8.extend(b.map(|v| (v * 8.0) as i8 as u8));
    }

    let f32s: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x: Vec<f32> = (0..k).map(|i| (i * 31 % 17) as f32 / 8.0 - 1.0).collect();
    let bias: Vec<f32> = (0..n).map(|i| i as f32 / 4.0).collect();
    let want = naive(&x, &v, k);
    for (ty, bytes) in [(Type::F32, f32s), (Type::Q8_0, q8)] {
      let g = Gguf::with_tensors(&[("w", &[k, n], ty, &bytes)]);
      let l = super::Linear::new(&[g.tensor("w", &[k, n]).unwrap()], bias.clone()).unwrap();
      let mut c = vec![0.0; n];
      super::gemv(&x, &l, &mut c, Epilogue::Gelu);
      for (i, (c, w)) in c.iter().zip(&want).enumerate() {
        let want = super::ops::gelu(w + bias[i]);
        if ty == Type::F32 {
          assert_eq!(*c, want, "{ty:?} {i}");
        } else {
          assert!((c - want).abs() <= 5e-4 * want.abs().max(1.0), "{ty:?} {i}: {c} vs {want}");
        }
      }
      let mut raw = vec![0.0; n];
      super::gemv(&x, &l, &mut raw, Epilogue::Bias);
      let want_idx = (0..n).fold(0, |best, i| if raw[i] > raw[best] { i } else { best }) as u32;
      assert_eq!(super::gemv_argmax(&x, &l), want_idx, "{ty:?} argmax");
    }
  }

  fn f32_linear(dims: &[usize], values: &[f32], bias: Vec<f32>) -> super::Linear {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let g = Gguf::with_tensors(&[("w", dims, Type::F32, &bytes)]);
    super::Linear::new(&[g.tensor("w", dims).unwrap()], bias).unwrap()
  }

  #[test]
  fn gemm_without_rows_or_summed_dimension() {
    let (k, n) = (64, 8);
    let l = f32_linear(&[k, n], &vec![1.0; k * n], vec![]);
    // m == 0: no rows, and c keeps its values.
    let mut c = vec![7.0; n];
    super::gemm(&[], &l, &mut c, 0, Epilogue::Bias);
    assert_eq!(c, vec![7.0; n]);

    // k == 0: nothing is summed, so nothing is written either.
    let l = f32_linear(&[0, n], &[], vec![1.0; n]);
    let mut c = vec![7.0; n];
    super::gemm(&[], &l, &mut c, 1, Epilogue::Bias);
    assert_eq!(c, vec![7.0; n]);
  }

  #[test]
  #[should_panic(expected = "needs 8")]
  fn gemm_short_output_panics() {
    let (k, n, m) = (32, 4, 2);
    let l = f32_linear(&[k, n], &vec![1.0; k * n], vec![]);
    let mut c = vec![0.0; m * n - 1];
    super::gemm(&vec![1.0; m * k], &l, &mut c, m, Epilogue::Bias);
  }

  #[test]
  fn linear_q8_rows_agree_with_its_width() {
    // [64, 2, 2] flattens to rows of 128 for Linear, but Q8_0's rows are 64 wide.
    let bytes = vec![0u8; 8 * 34];
    let g = Gguf::with_tensors(&[("w", &[64, 2, 2], Type::Q8_0, &bytes)]);
    let t = g.tensor("w", &[64, 2, 2]).unwrap();
    assert_eq!(super::Q8::new(&[&t]).unwrap().k, 64);
    let err = match super::Linear::new(&[t], vec![]) {
      Ok(_) => panic!("a 3D Q8_0 weight was accepted"),
      Err(err) => err.to_string(),
    };
    assert!(err.contains("Q8_0 rows are 64 wide, not 128"), "{err}");
  }

  #[test]
  fn header_only_linear_validates_without_buffers() {
    let (k, n) = (32, 2);
    let q8 = vec![0u8; 2 * 34];
    let f16s = vec![0u8; k * n * 2];
    let f32s = vec![0u8; k * n * 4];
    let g = Gguf::with_tensors(&[
      ("q8", &[k, n], Type::Q8_0, &q8),
      ("f16", &[k, n], Type::F16, &f16s),
      ("f32", &[k, n], Type::F32, &f32s),
    ])
    .without_data();
    for name in ["q8", "f16", "f32"] {
      let t = g.tensor(name, &[k, n]).unwrap();
      assert!(!t.has_data(), "{name}");
      let l = super::Linear::new(&[t], vec![0.0; n]).unwrap();
      assert_eq!((l.n, l.k), (n, k), "{name}");
      match &l.w {
        super::Weights::Q8(q) => assert_eq!((q.q.capacity(), q.d.capacity()), (0, 0), "{name}"),
        #[cfg(target_arch = "x86_64")]
        super::Weights::Q8Packed(q) => {
          assert_eq!((q.q.capacity(), q.d.capacity()), (0, 0), "{name}")
        }
        super::Weights::F16(w) => assert_eq!(w.capacity(), 0, "{name}"),
        #[cfg(target_arch = "x86_64")]
        super::Weights::F16Vnni(q) => {
          assert_eq!((q.q.capacity(), q.d.capacity()), (0, 0), "{name}")
        }
        super::Weights::F32(w) => assert_eq!(w.capacity(), 0, "{name}"),
      }
    }

    // The bias is still validated without data.
    let t = g.tensor("f32", &[k, n]).unwrap();
    assert!(super::Linear::new(&[t], vec![0.0; n - 1]).is_err());
    let t = g.tensor("q8", &[k, n]).unwrap();
    let l = super::Linear::for_gemm(&[t], vec![0.0; n]).unwrap();
    assert!(matches!(&l.w, super::Weights::Q8(q) if q.q.capacity() == 0 && q.d.capacity() == 0));
  }

  fn q8_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for b in values.as_chunks::<32>().0 {
      let max = b.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
      let d = f16::from_f32(if max > 0.0 { max / 127.0 } else { 0.0 });
      let df = d.to_f32();
      out.extend(d.to_le_bytes());
      for &v in b {
        let q = if df > 0.0 { (v / df).round().clamp(-127.0, 127.0) as i8 } else { 0 };
        out.push(q as u8);
      }
    }
    out
  }

  #[test]
  fn prepacked_q8_matches_row_major_bit_exact() {
    let epilogues = [
      Epilogue::Bias,
      Epilogue::Silu,
      Epilogue::Relu,
      Epilogue::Residual(0.5),
      Epilogue::Residual(1.0),
      Epilogue::Gelu,
      Epilogue::GeluResidual,
      Epilogue::Tanh,
      Epilogue::SwishR,
      Epilogue::SwishL,
    ];
    // Exercise aligned and unaligned `n` (odd panel counts too), aligned and unaligned `m`,
    // and multiple `k` widths.
    let shapes = [
      (64, 16, 6),
      (64, 19, 1),
      (64, 32, 13),
      (64, 48, 7),
      (64, 53, 18),
      (256, 33, 5),
      (256, 64, 12),
      (768, 49, 9),
    ];
    for &(k, n, m) in &shapes {
      let w: Vec<f32> = (0..n * k)
        .map(|i: usize| (((i.wrapping_mul(7919) ^ (i >> 3)) % 251) as f32 - 125.0) / 32.0)
        .collect();
      let q8 = q8_bytes(&w);
      let g = Gguf::with_tensors(&[("w", &[k, n], Type::Q8_0, &q8)]);
      let t = g.tensor("w", &[k, n]).unwrap();
      let bias: Vec<f32> = (0..n).map(|i| (i as f32 * 0.13) - 1.5).collect();
      let l_new = super::Linear::new(std::slice::from_ref(&t), bias.clone()).unwrap();
      let l_gemm = super::Linear::for_gemm(&[t], bias).unwrap();
      let a: Vec<f32> = (0..m * k)
        .map(|i: usize| (((i.wrapping_mul(2654435761) >> 16) % 1021) as f32 - 510.0) / 64.0)
        .collect();
      for (ei, &epilogue) in epilogues.iter().enumerate() {
        let mut c_new: Vec<f32> = (0..m * n).map(|i| (i % 17) as f32 * 0.25 - 2.0).collect();
        let mut c_gemm = c_new.clone();
        super::gemm(&a, &l_new, &mut c_new, m, epilogue);
        super::gemm(&a, &l_gemm, &mut c_gemm, m, epilogue);
        for i in 0..m * n {
          assert_eq!(
            c_new[i].to_bits(),
            c_gemm[i].to_bits(),
            "k={k} n={n} m={m} epilogue={ei} i={i}: {} vs {}",
            c_new[i],
            c_gemm[i]
          );
        }
      }
      // `row_into` matches `Linear::new` bit-for-bit across all rows (including partial panel).
      let mut r_new = vec![0.0; k];
      let mut r_gemm = vec![0.0; k];
      for r in 0..n {
        l_new.row_into(r, &mut r_new);
        l_gemm.row_into(r, &mut r_gemm);
        for i in 0..k {
          assert_eq!(r_new[i].to_bits(), r_gemm[i].to_bits(), "row_into k={k} n={n} r={r} i={i}");
        }
      }
    }
  }

  #[test]
  fn prepacked_q8_fc2_fallback_and_pack_match_bit_exact() {
    // `k > 2 * n` with `Residual(1.0)` triggers `allows_i16_q8 == false` (f16-rounded f32 path).
    let (k, n, m) = (256, 40, 11);
    let w: Vec<f32> =
      (0..n * k).map(|i: usize| (((i.wrapping_mul(4099) % 199) as f32) - 99.0) / 37.0).collect();
    let q8 = q8_bytes(&w);
    let g = Gguf::with_tensors(&[("w", &[k, n], Type::Q8_0, &q8)]);
    let t = g.tensor("w", &[k, n]).unwrap();
    let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.05 - 1.0).collect();
    let l_new = super::Linear::new(std::slice::from_ref(&t), bias.clone()).unwrap();
    let l_gemm = super::Linear::for_gemm(&[t], bias).unwrap();
    assert!(!super::allows_i16_q8(k, n, Epilogue::Residual(1.0)));

    let a: Vec<f32> = (0..m * k).map(|i| ((i * 31 % 67) as f32 - 33.0) / 16.0).collect();
    let mut c_new: Vec<f32> = (0..m * n).map(|i| (i % 13) as f32 * 0.5 - 3.0).collect();
    let mut c_gemm = c_new.clone();
    super::gemm(&a, &l_new, &mut c_new, m, Epilogue::Residual(1.0));
    super::gemm(&a, &l_gemm, &mut c_gemm, m, Epilogue::Residual(1.0));
    for i in 0..m * n {
      assert_eq!(c_new[i].to_bits(), c_gemm[i].to_bits(), "fc2 i={i}");
    }

    // Verify `Linear::pack` directly for both full and partial panels.
    let mut p_new = vec![0.0; k * super::NR];
    let mut p_gemm = vec![0.0; k * super::NR];
    let mut wide = vec![0.0; k];
    for p in 0..n.div_ceil(super::NR) {
      l_new.pack(p, &mut p_new, &mut wide);
      l_gemm.pack(p, &mut p_gemm, &mut wide);
      for i in 0..k * super::NR {
        assert_eq!(p_new[i].to_bits(), p_gemm[i].to_bits(), "pack p={p} i={i}");
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[test]
  fn prepacked_q8_matches_scalar_packer_and_all_vnni_tiles() {
    let (k, n) = (96, 37);
    let w: Vec<f32> =
      (0..n * k).map(|i: usize| (((i.wrapping_mul(1031) % 255) as f32) - 127.0) / 29.0).collect();
    let q8 = q8_bytes(&w);
    let g = Gguf::with_tensors(&[("w", &[k, n], Type::Q8_0, &q8)]);
    let t = g.tensor("w", &[k, n]).unwrap();
    let q8_mat = super::Q8::new(&[&t]).unwrap();
    let packed = super::x86::pack_q8_i8_all(&q8_mat, n);
    let kq = k * super::NR;
    let kd = (k / 32) * super::NR;
    for p in 0..n.div_ceil(super::NR) {
      let mut sq = vec![0i8; kq];
      let mut sd = vec![0.0f32; kd];
      super::x86::pack_q8_i8_scalar(&q8_mat, n, p, &mut sq, &mut sd);
      assert_eq!(&packed.q[p * kq..][..kq], &sq[..], "q panel {p}");
      assert_eq!(&packed.d[p * kd..][..kd], &sd[..], "d panel {p}");
    }

    if let Some(vnni) = crate::cpu::x86::vnni() {
      let a_raw: Vec<f32> =
        (0..super::MR * k).map(|i| ((i * 73 % 197) as f32 - 98.0) / 13.0).collect();
      let mut aq = vec![0i16; super::MR * k];
      let mut ad = vec![0.0f32; super::MR * (k / 32)];
      for r in 0..super::MR {
        // SAFETY: `vnni().is_some()` implies AVX2+FMA.
        unsafe {
          super::x86::quantize(
            &a_raw[r * k..][..k],
            &mut aq[r * k..][..k],
            &mut ad[r * (k / 32)..][..k / 32],
          );
        }
      }
      let a_rows: [&[i16]; super::MR] = std::array::from_fn(|r| &aq[r * k..][..k]);
      let ad_rows: [&[f32]; super::MR] = std::array::from_fn(|r| &ad[r * (k / 32)..][..k / 32]);
      let mut pq0 = vec![0i16; kq];
      let mut pd0 = vec![0.0f32; kd];
      let mut pq1 = vec![0i16; kq];
      let mut pd1 = vec![0.0f32; kd];
      super::x86::pack(&q8_mat, n, 0, &mut pq0, &mut pd0);
      super::x86::pack(&q8_mat, n, 1, &mut pq1, &mut pd1);
      let pq0_i8 = &packed.q[0..kq];
      let pd0_f = &packed.d[0..kd];
      let pq1_i8 = &packed.q[kq..2 * kq];
      let pd1_f = &packed.d[kd..2 * kd];

      match vnni {
        crate::cpu::x86::Vnni::Avx => {
          // SAFETY: CPU has AVX-VNNI.
          let want = unsafe { super::x86::tile_i16(a_rows, ad_rows, &pq0, &pd0, k) };
          // SAFETY: CPU has AVX-VNNI.
          let got = unsafe { super::x86::tile_i16_packed_avx(a_rows, ad_rows, pq0_i8, pd0_f, k) };
          assert_tile_bits_eq(&want, &got, "avx");
        }
        crate::cpu::x86::Vnni::Avx512 => {
          // SAFETY: CPU has AVX512-VNNI + AVX512VL.
          let want_evex = unsafe { super::x86::tile_i16_evex(a_rows, ad_rows, &pq0, &pd0, k) };
          // SAFETY: CPU has AVX512-VNNI + AVX512VL.
          let got_evex =
            unsafe { super::x86::tile_i16_packed_evex(a_rows, ad_rows, pq0_i8, pd0_f, k) };
          assert_tile_bits_eq(&want_evex, &got_evex, "evex");
          if crate::cpu::x86::avx512_vnni_bw() {
            // SAFETY: CPU has AVX512F + AVX512BW + AVX512VNNI + AVX512VL.
            let want_512 = unsafe { super::x86::tile_i16_avx512(a_rows, ad_rows, &pq0, &pd0, k) };
            // SAFETY: CPU has AVX512F + AVX512BW + AVX512VNNI + AVX512VL.
            let got_512 =
              unsafe { super::x86::tile_i16_packed_avx512(a_rows, ad_rows, pq0_i8, pd0_f, k) };
            assert_tile_bits_eq(&want_512, &got_512, "avx512");
            // SAFETY: CPU has AVX512F + AVX512BW + AVX512VNNI + AVX512VL.
            let (want0, want1) =
              unsafe { super::x86::tile_i16_avx512_x2(a_rows, ad_rows, &pq0, &pd0, &pq1, &pd1, k) };
            // SAFETY: CPU has AVX512F + AVX512BW + AVX512VNNI + AVX512VL.
            let (got0, got1) = unsafe {
              super::x86::tile_i16_packed_avx512_x2(
                a_rows, ad_rows, pq0_i8, pd0_f, pq1_i8, pd1_f, k,
              )
            };
            assert_tile_bits_eq(&want0, &got0, "avx512_x2_0");
            assert_tile_bits_eq(&want1, &got1, "avx512_x2_1");
          }
        }
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  fn assert_tile_bits_eq(
    a: &[[f32; super::NR]; super::MR],
    b: &[[f32; super::NR]; super::MR],
    label: &str,
  ) {
    for r in 0..super::MR {
      for c in 0..super::NR {
        assert_eq!(a[r][c].to_bits(), b[r][c].to_bits(), "{label} r={r} c={c}");
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[test]
  fn f16c_pack_and_to_half_slice_are_bit_exact() {
    if !crate::cpu::x86::avx2_f16c() {
      return;
    }
    let mut vals = vec![
      0.0f32,
      -0.0,
      1.0,
      -1.0,
      f32::from_bits(0x3880_0000),
      f32::from_bits(0x387f_ffff),
      f32::from_bits(0x3380_0000),
      f32::from_bits(0x3300_0001),
      65504.0,
      -65504.0,
      65519.99,
      65520.0,
      -65520.0,
      1.0e10,
      -1.0e10,
      f32::INFINITY,
      f32::NEG_INFINITY,
      f32::NAN,
    ];
    for i in 0..64 {
      vals.push((i as f32 - 31.5) * 0.375);
    }
    let mut got = vec![0.0f32; vals.len()];
    // SAFETY: checked `avx2_f16c()` above.
    unsafe { super::to_half_slice_f16c(&vals, &mut got) };
    for (i, (&x, &g)) in vals.iter().zip(&got).enumerate() {
      let w = super::to_half(x);
      if w.is_nan() {
        assert!(g.is_nan(), "idx {i}: expected NaN, got {g}");
      } else {
        assert_eq!(g.to_bits(), w.to_bits(), "idx {i}: x={x:e} got={g:e} want={w:e}");
      }
    }

    let (n, k) = (32, 64);
    let w: Vec<f16> =
      (0..n * k).map(|i| f16::from_f32(((i * 37 % 41) as f32 - 20.0) * 0.125)).collect();
    for p in 0..2 {
      let mut got_p = vec![0.0f32; k * super::NR];
      // SAFETY: full 16-row panel in bounds, `k` is a multiple of 8, and `avx2_f16c()` is true.
      unsafe { super::x86::pack_f16_f32_avx2(&w, k, p * super::NR, &mut got_p) };
      for j in 0..super::NR {
        for kk in 0..k {
          let want = w[(p * super::NR + j) * k + kk].to_f32();
          assert_eq!(got_p[kk * super::NR + j].to_bits(), want.to_bits(), "p={p} j={j} kk={kk}");
        }
      }
    }
  }

  #[test]
  fn f16_vnni_overflow_stress() {
    let (k, n, m) = (128, 32, 7);
    for &(sa, sw) in &[(1.0f32, 1.0f32), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)] {
      let w: Vec<f32> =
        (0..n * k).map(|i| sw * if (i + i / k) % 2 == 0 { 100.0 } else { -100.0 }).collect();
      let f16s: Vec<u8> = w.iter().flat_map(|v| f16::from_f32(*v).to_le_bytes()).collect();
      let a: Vec<f32> =
        (0..m * k).map(|i| sa * if (i + i / k) % 2 == 0 { 100.0 } else { -100.0 }).collect();
      let g = Gguf::with_tensors(&[("w", &[k, n], Type::F16, &f16s)]);
      let l_gemm = super::Linear::for_gemm(&[g.tensor("w", &[k, n]).unwrap()], vec![]).unwrap();
      let mut c = vec![0.0; m * n];
      super::gemm(&a, &l_gemm, &mut c, m, Epilogue::Bias);
      let want = naive(&a, &w, k);
      for (i, (&got, &w)) in c.iter().zip(&want).enumerate() {
        let rel = (got - w).abs() / w.abs().max(1.0);
        assert!(rel < 5e-4, "signs=({sa},{sw}) i={i}: got={got} want={w} rel={rel:e}");
      }
    }

    #[cfg(target_arch = "x86_64")]
    if crate::cpu::x86::vnni().is_some() {
      let tricky = [
        8191.0f32, -8191.0, 8191.0, 8191.0, -8191.0, -8191.0, 8190.5, -8190.5, 8191.0, 8191.0,
        -8191.0, 8191.0, 0.0, -0.0, 1e-3, -1e-3, 8191.0, 8191.0, 8191.0, 8191.0, -8191.0, -8191.0,
        -8191.0, -8191.0, 8191.0, -8191.0, 8191.0, -8191.0, 8191.0, 8191.0, 8191.0, 8191.0,
      ];
      let mut q = [0i16; 32];
      let mut d = [0.0f32; 1];
      // SAFETY: `vnni().is_some()` implies AVX2+FMA.
      unsafe { super::x86::quantize_scaled(&tricky, &mut q, &mut d, super::x86::Q13_MAX) };
      for &v in &q {
        assert!((-8191..=8191).contains(&v), "quantized value {v} out of [-8191, 8191]");
      }
    }
  }

  #[test]
  fn f16_vnni_accuracy_and_epilogues() {
    let (n, m) = (40, 13);
    let epilogues = [Epilogue::Bias, Epilogue::Residual(1.0), Epilogue::Silu];
    for &k in &[64usize, 256, 768] {
      let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ (k as u64);
      let mut next_f32 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
      };
      let w_f16: Vec<f16> = (0..n * k).map(|_| f16::from_f32(next_f32() * 0.5)).collect();
      let w_f32: Vec<f32> = w_f16.iter().map(|v| v.to_f32()).collect();
      let f16s: Vec<u8> = w_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
      // Compare `F16Vnni` against exact `f32` dot on raw `f32` activations (where `Linear::new`
      // incurs its own `f16` activation rounding of ~2e-4), and directly against `Linear::new` on
      // `f16`-exact activations (zero activation rounding in `Linear::new`).
      let a_f32: Vec<f32> = (0..m * k).map(|_| next_f32() * 2.0).collect();
      let a_f16: Vec<f32> = a_f32.iter().map(|&v| f16::from_f32(v).to_f32()).collect();
      let bias: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03) - 0.5).collect();
      let g = Gguf::with_tensors(&[("w", &[k, n], Type::F16, &f16s)]);
      let t = g.tensor("w", &[k, n]).unwrap();
      let l_new = super::Linear::new(std::slice::from_ref(&t), bias.clone()).unwrap();
      let l_gemm = super::Linear::for_gemm(&[t], bias).unwrap();
      #[cfg(target_arch = "x86_64")]
      if crate::cpu::x86::vnni().is_some() {
        assert!(matches!(l_gemm.w, super::Weights::F16Vnni(_)));
      } else {
        assert!(matches!(l_gemm.w, super::Weights::F16(_)));
      }
      let raw_exact = naive(&a_f32, &w_f32, k);
      for (ei, &epilogue) in epilogues.iter().enumerate() {
        let init: Vec<f32> = (0..m * n).map(|i| (i % 11) as f32 * 0.1 - 0.5).collect();

        // Raw `f32` activations vs exact `f32` reference.
        let mut c_exact = init.clone();
        let mut c_gemm_f32 = init.clone();
        super::gemm(&a_f32, &l_gemm, &mut c_gemm_f32, m, epilogue);
        for (i, (&dot, &b)) in raw_exact.iter().zip(l_new.bias.iter().cycle()).enumerate() {
          super::finish(&mut c_exact[i..i + 1], &[dot], &[b], epilogue);
        }
        let max_exact = c_exact.iter().fold(0.0f32, |mx, &v| mx.max(v.abs())).max(1.0);
        let err_f32 =
          c_exact.iter().zip(&c_gemm_f32).fold(0.0f32, |mx, (&w, &g)| mx.max((g - w).abs()));
        assert!(
          err_f32 <= 2e-4 * max_exact,
          "f32 ref k={k} ep={ei}: err={err_f32:e} max={max_exact:e} ratio={:e}",
          err_f32 / max_exact
        );

        // `f16`-exact activations vs `Linear::new` (`F16` baseline).
        let mut c_new = init.clone();
        let mut c_gemm = init;
        super::gemm(&a_f16, &l_new, &mut c_new, m, epilogue);
        super::gemm(&a_f16, &l_gemm, &mut c_gemm, m, epilogue);
        let max_want = c_new.iter().fold(0.0f32, |mx, &v| mx.max(v.abs())).max(1.0);
        let max_err = c_new.iter().zip(&c_gemm).fold(0.0f32, |mx, (&w, &g)| mx.max((g - w).abs()));
        assert!(
          max_err <= 2e-4 * max_want,
          "k={k} epilogue={ei}: max_err={max_err:e} max_want={max_want:e} ratio={:e}",
          max_err / max_want
        );
      }
    }
  }

  #[test]
  fn gemm_norm_matches_separate_norm_and_gemm_bit_exact() {
    let n = 40;
    let epilogues =
      [Epilogue::Bias, Epilogue::Silu, Epilogue::Residual(0.5), Epilogue::Residual(1.0)];
    for k in [64usize, 128] {
      let w_raw: Vec<f32> = (0..n * k)
        .map(|i: usize| (((i.wrapping_mul(7919) ^ (i >> 3)) % 251) as f32 - 125.0) / 32.0)
        .collect();
      let q8 = q8_bytes(&w_raw);
      let f16_bytes: Vec<u8> = w_raw.iter().flat_map(|&v| f16::from_f32(v).to_le_bytes()).collect();
      let f32_bytes: Vec<u8> = w_raw.iter().flat_map(|&v| v.to_le_bytes()).collect();
      let g = Gguf::with_tensors(&[
        ("q8", &[k, n], Type::Q8_0, &q8),
        ("f16", &[k, n], Type::F16, &f16_bytes),
        ("f32", &[k, n], Type::F32, &f32_bytes),
      ]);
      let bias: Vec<f32> = (0..n).map(|i| (i as f32 * 0.17) - 2.0).collect();
      let linears = [
        ("q8_new", super::Linear::new(&[g.tensor("q8", &[k, n]).unwrap()], bias.clone()).unwrap()),
        (
          "q8_for_gemm",
          super::Linear::for_gemm(&[g.tensor("q8", &[k, n]).unwrap()], bias.clone()).unwrap(),
        ),
        ("f16", super::Linear::new(&[g.tensor("f16", &[k, n]).unwrap()], bias.clone()).unwrap()),
        ("f32", super::Linear::new(&[g.tensor("f32", &[k, n]).unwrap()], bias).unwrap()),
      ];
      let nw: Vec<f32> = (0..k).map(|i| 0.5 + (i % 19) as f32 * 0.07).collect();
      let nb: Vec<f32> = (0..k).map(|i| (i % 23) as f32 * 0.05 - 0.5).collect();

      for m in [1usize, 7, 40] {
        let x: Vec<f32> = (0..m * k)
          .map(|i: usize| (((i.wrapping_mul(2654435761) >> 16) % 1021) as f32 - 510.0) / 64.0)
          .collect();
        let mut y_layer = vec![0.0; m * k];
        let mut y_rms = vec![0.0; m * k];
        super::ops::layer_norm(&x, (&nw, &nb), &mut y_layer, None);
        super::ops::rms_norm(&x, &nw, &mut y_rms, 1e-6);

        for (label, linear) in &linears {
          for (ei, &epilogue) in epilogues.iter().enumerate() {
            let init_c: Vec<f32> = (0..m * n).map(|i| (i % 17) as f32 * 0.25 - 2.0).collect();

            let mut want_l = init_c.clone();
            let mut got_l = init_c.clone();
            super::gemm(&y_layer, linear, &mut want_l, m, epilogue);
            super::gemm_norm(
              &x,
              super::Norm::Layer { w: &nw, b: &nb, eps: 1e-5 },
              linear,
              &mut got_l,
              m,
              epilogue,
            );
            for i in 0..m * n {
              assert_eq!(
                got_l[i].to_bits(),
                want_l[i].to_bits(),
                "layer {label} k={k} m={m} epilogue={ei} i={i}: {} vs {}",
                got_l[i],
                want_l[i]
              );
            }

            let mut want_r = init_c.clone();
            let mut got_r = init_c;
            super::gemm(&y_rms, linear, &mut want_r, m, epilogue);
            super::gemm_norm(
              &x,
              super::Norm::Rms { w: &nw, eps: 1e-6 },
              linear,
              &mut got_r,
              m,
              epilogue,
            );
            for i in 0..m * n {
              assert_eq!(
                got_r[i].to_bits(),
                want_r[i].to_bits(),
                "rms {label} k={k} m={m} epilogue={ei} i={i}: {} vs {}",
                got_r[i],
                want_r[i]
              );
            }
          }
        }
      }
    }
  }

  #[test]
  fn f16_vnni_row_pack_gemv_and_nonfinite_fallback() {
    let (k, n) = (96, 40);
    let w_f16: Vec<f16> = (0..n * k)
      .map(|i: usize| {
        f16::from_f32((((i.wrapping_mul(7919) ^ (i >> 2)) % 197) as f32 - 98.0) / 32.0)
      })
      .collect();
    let f16s: Vec<u8> = w_f16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.05 - 0.7).collect();
    let g = Gguf::with_tensors(&[("w", &[k, n], Type::F16, &f16s)]);
    let t = g.tensor("w", &[k, n]).unwrap();
    let l_new = super::Linear::new(std::slice::from_ref(&t), bias.clone()).unwrap();
    let l_gemm = super::Linear::for_gemm(&[t], bias).unwrap();

    // `row_into`
    let mut r_new = vec![0.0; k];
    let mut r_gemm = vec![0.0; k];
    for r in 0..n {
      l_new.row_into(r, &mut r_new);
      l_gemm.row_into(r, &mut r_gemm);
      let max_r = r_new.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1.0);
      for i in 0..k {
        assert!(
          (r_gemm[i] - r_new[i]).abs() <= 2e-4 * max_r,
          "row_into r={r} i={i}: {} vs {}",
          r_gemm[i],
          r_new[i]
        );
      }
    }

    // `Linear::pack`
    let mut p_new = vec![0.0; k * super::NR];
    let mut p_gemm = vec![0.0; k * super::NR];
    let mut wide = vec![0.0; k];
    for p in 0..n.div_ceil(super::NR) {
      l_new.pack(p, &mut p_new, &mut wide);
      l_gemm.pack(p, &mut p_gemm, &mut wide);
      for i in 0..k * super::NR {
        assert!(
          (p_gemm[i] - p_new[i]).abs() <= 2e-3,
          "pack p={p} i={i}: {} vs {}",
          p_gemm[i],
          p_new[i]
        );
      }
    }

    // `gemv` and `gemv_argmax`
    let x: Vec<f32> = (0..k).map(|i| ((i * 29 % 43) as f32 - 21.0) / 16.0).collect();
    let mut y_new = vec![0.0; n];
    let mut y_gemm = vec![0.0; n];
    super::gemv(&x, &l_new, &mut y_new, Epilogue::Bias);
    super::gemv(&x, &l_gemm, &mut y_gemm, Epilogue::Bias);
    let max_y = y_new.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1.0);
    for i in 0..n {
      assert!(
        (y_gemm[i] - y_new[i]).abs() <= 2e-4 * max_y,
        "gemv i={i}: {} vs {}",
        y_gemm[i],
        y_new[i]
      );
    }
    assert_eq!(super::gemv_argmax(&x, &l_gemm), super::gemv_argmax(&x, &l_new));

    // Non-finite weights fall back to `Weights::F16`.
    for &(bad, idx) in
      &[(f16::INFINITY, 17), (f16::NEG_INFINITY, 16 * k + 5), (f16::NAN, (n - 1) * k + k - 1)]
    {
      let mut bad_w = w_f16.clone();
      bad_w[idx] = bad;
      let bad_bytes: Vec<u8> = bad_w.iter().flat_map(|v| v.to_le_bytes()).collect();
      let g = Gguf::with_tensors(&[("w", &[k, n], Type::F16, &bad_bytes)]);
      let l = super::Linear::for_gemm(&[g.tensor("w", &[k, n]).unwrap()], vec![]).unwrap();
      assert!(matches!(l.w, super::Weights::F16(_)), "bad={bad} idx={idx}");
    }
  }

  #[test]
  fn product_of_panels() {
    // b [k][n] with n = 20 (a panel and a part), 7 of its k = 9 rows given.
    let (m, k, n, rows) = (7, 9, 20, 7);
    let a: Vec<f32> = (0..m * k).map(|i| (i % 5) as f32 - 2.0).collect();
    let b: Vec<f32> = (0..rows * n).map(|i| (i % 7) as f32 / 2.0).collect();
    let panels = super::panels(&b, n, n, k, rows, true);
    let mut c = vec![0.0; m * 32];
    super::product(&a, k, m, &panels, k, &mut c, 32);
    for i in 0..m {
      for j in 0..n {
        let want: f32 = (0..rows).map(|kk| a[i * k + kk] * b[kk * n + j]).sum();
        assert_eq!(c[i * 32 + j], want, "{i} {j}");
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[test]
  fn panels_into_avx2_matches_scalar_bit_exact() {
    if !crate::cpu::x86::avx2() {
      return;
    }
    // Cover aligned and unaligned `n`, `k`, `rows`, `ld`, including 4x8, 4x4, and 1..3 tails,
    // full panels + partial trailing panel, and `rows < k` zero padding.
    let cases = [
      (16, 4, 4, 4),
      (16, 5, 5, 7),
      (16, 7, 7, 9),
      (16, 8, 8, 8),
      (16, 9, 9, 13),
      (16, 12, 12, 15),
      (16, 13, 13, 17),
      (16, 15, 19, 21),
      (16, 48, 48, 48),
      (16, 64, 64, 64),
      (17, 11, 16, 13),
      (32, 3, 5, 7),
      (33, 29, 32, 35),
      (49, 48, 64, 53),
      (50, 64, 64, 71),
      (64, 17, 24, 19),
    ];
    for &(n, rows, k, ld) in &cases {
      let mut b = vec![f32::from_bits(0x7fc0_1234); n * ld];
      for r in 0..n {
        for c in 0..rows {
          let i = r * ld + c;
          let v = match i % 29 {
            0 => -0.0f32,
            1 => 0.0f32,
            2 => f32::from_bits(0x0000_0007),
            3 => f32::from_bits(0x7f80_0000),
            4 => f32::from_bits(0xff80_0000),
            5 => f32::from_bits(0x7fc0_abcd),
            _ => ((i.wrapping_mul(2654435761) >> 8) as f32) * 0.001 - 10.0,
          };
          b[i] = v;
        }
      }
      let num_panels = n.div_ceil(super::NR);
      let mut got = vec![f32::from_bits(0xdead_beef); num_panels * k * super::NR];
      let mut want = vec![f32::from_bits(0xdead_beef); num_panels * k * super::NR];
      super::panels_into(&b, ld, n, k, rows, false, &mut got);
      for (p, wp) in want.chunks_exact_mut(k * super::NR).enumerate() {
        let row0 = p * super::NR;
        let valid = super::NR.min(n - row0);
        super::pack_panel_scalar(&b, ld, valid, k, rows, row0, wp);
      }
      for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
          g.to_bits(),
          w.to_bits(),
          "n={n} rows={rows} k={k} ld={ld} i={i}: {:#010x} vs {:#010x}",
          g.to_bits(),
          w.to_bits()
        );
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[test]
  fn tile_f32_avx512_matches_avx2_bit_exact() {
    if !crate::cpu::x86::avx512f() {
      return;
    }
    for &k in &[1usize, 7, 16, 48, 63, 64, 129] {
      let a_data: Vec<f32> = (0..super::MR * k)
        .map(|i| (((i.wrapping_mul(7919) ^ (i >> 2)) % 251) as f32 - 125.0) / 31.0)
        .collect();
      let a_rows: [&[f32]; super::MR] = std::array::from_fn(|r| &a_data[r * k..][..k]);
      let b: Vec<f32> = (0..k * super::NR)
        .map(|i| (((i.wrapping_mul(104729) ^ (i >> 3)) % 257) as f32 - 128.0) / 19.0)
        .collect();
      // SAFETY: `avx512f()` implies AVX2+FMA on x86_64.
      let want = unsafe { super::x86::tile(a_rows, &b, k) };
      // SAFETY: checked `avx512f()` above.
      let got = unsafe { super::x86::tile_f32_avx512(a_rows, &b, k) };
      assert_tile_bits_eq(&want, &got, &format!("tile_f32_avx512 k={k}"));
    }

    // Odd trailing panel (`3 * NR = 48` and partial `n = 37`) across product_strided,
    // product_bias, and jobs_f32.
    let (m, k, n) = (13, 64, 48);
    let a: Vec<f32> = (0..m * k).map(|i| ((i * 31 % 67) as f32 - 33.0) / 16.0).collect();
    let b_raw: Vec<f32> = (0..n * k).map(|i| ((i * 53 % 97) as f32 - 48.0) / 17.0).collect();
    let b_panels = super::panels(&b_raw, k, n, k, k, false);
    let mut c_strided = vec![0.0; m * n];
    super::product_strided(
      &a,
      &b_panels,
      &mut c_strided,
      super::ProductStridedArgs { lda: k, m, b_rows: k, k, ldc: n },
    );
    for i in (0..m).step_by(super::MR) {
      let a_rows = super::clamped_rows(&a, k, k, i, m);
      for p in 0..n / super::NR {
        // SAFETY: `avx512f()` implies AVX2+FMA.
        let want =
          unsafe { super::x86::tile(a_rows, &b_panels[p * k * super::NR..][..k * super::NR], k) };
        for (dr, row) in (i..(i + super::MR).min(m)).enumerate() {
          for c in 0..super::NR {
            assert_eq!(
              c_strided[row * n + p * super::NR + c].to_bits(),
              want[dr][c].to_bits(),
              "product_strided row={row} p={p} c={c}"
            );
          }
        }
      }
    }

    let n_part = 37;
    let b_part = super::panels(&b_raw[..n_part * k], k, n_part, k, k, false);
    let bias: Vec<f32> = (0..n_part).map(|i| i as f32 * 0.125 - 2.0).collect();
    let mut c_bias = vec![0.0; m * n_part];
    super::product_bias(
      &a,
      &b_part,
      &bias,
      &mut c_bias,
      super::ProductBiasArgs { lda: k, m, n: n_part, k, ldc: n_part, epilogue: Epilogue::Bias },
    );
    for i in (0..m).step_by(super::MR) {
      let a_rows = super::clamped_rows(&a, k, k, i, m);
      for p in 0..n_part.div_ceil(super::NR) {
        // SAFETY: `avx512f()` implies AVX2+FMA.
        let want =
          unsafe { super::x86::tile(a_rows, &b_part[p * k * super::NR..][..k * super::NR], k) };
        let col0 = p * super::NR;
        let len = super::NR.min(n_part - col0);
        for (dr, row) in (i..(i + super::MR).min(m)).enumerate() {
          for c in 0..len {
            let want_v = want[dr][c] + bias[col0 + c];
            assert_eq!(
              c_bias[row * n_part + col0 + c].to_bits(),
              want_v.to_bits(),
              "product_bias row={row} p={p} c={c}"
            );
          }
        }
      }
    }

    // Odd panel count in `jobs_f32` (F32 linear layer).
    let l = f32_linear(&[k, n], &b_raw, vec![0.0; n]);
    let mut c_gemm = vec![0.0; m * n];
    super::jobs_f32(&l, &a, k, &mut c_gemm, m, Epilogue::Bias, k * super::NR);
    for i in (0..m).step_by(super::MR) {
      let a_rows = super::clamped_rows(&a, k, k, i, m);
      for p in 0..n / super::NR {
        let mut panel = vec![0.0; k * super::NR];
        let mut wide = vec![0.0; k];
        l.pack(p, &mut panel, &mut wide);
        // SAFETY: `avx512f()` implies AVX2+FMA.
        let want = unsafe { super::x86::tile(a_rows, &panel, k) };
        for (dr, row) in (i..(i + super::MR).min(m)).enumerate() {
          for c in 0..super::NR {
            assert_eq!(
              c_gemm[row * n + p * super::NR + c].to_bits(),
              want[dr][c].to_bits(),
              "jobs_f32 row={row} p={p} c={c}"
            );
          }
        }
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[test]
  fn finish_avx512_matches_avx2_bit_exact() {
    if !crate::cpu::x86::avx512f() {
      return;
    }
    let edges = [
      -100.0f32,
      -87.0,
      -86.999,
      -12.5,
      -1.0,
      -f32::from_bits(0x007f_ffff),
      -f32::from_bits(0x0000_0001),
      -0.0,
      0.0,
      f32::from_bits(0x0000_0001),
      f32::from_bits(0x007f_ffff),
      0.5,
      1.0,
      12.5,
      88.0,
      100.0,
      f32::NEG_INFINITY,
      f32::INFINITY,
      f32::NAN,
      -f32::NAN,
    ];
    let epilogues = [
      Epilogue::Bias,
      Epilogue::Relu,
      Epilogue::Residual(0.5),
      Epilogue::Residual(1.0),
      Epilogue::Silu,
    ];
    for &len in &[1usize, 7, 15, 16, 17, 32, 37] {
      let acc: Vec<f32> = (0..len).map(|i| edges[i % edges.len()]).collect();
      let bias_zero = vec![0.0f32; len];
      let bias_mix: Vec<f32> = (0..len).map(|i| (i % 9) as f32 * 0.25 - 1.0).collect();
      let c_init: Vec<f32> = (0..len).map(|i| (i % 11) as f32 * 0.5 - 2.5).collect();
      for (bi, bias) in [&bias_zero, &bias_mix].into_iter().enumerate() {
        for (ei, &epilogue) in epilogues.iter().enumerate() {
          let mut want = c_init.clone();
          let mut got = c_init.clone();
          // SAFETY: `avx512f()` implies AVX2+FMA.
          unsafe {
            super::finish_avx2(&mut want, &acc, bias, epilogue);
            super::finish_avx512(&mut got, &acc, bias, epilogue);
          }
          for i in 0..len {
            assert_eq!(
              got[i].to_bits(),
              want[i].to_bits(),
              "len={len} bi={bi} ei={ei} i={i}: got={} ({:#x}) want={} ({:#x})",
              got[i],
              got[i].to_bits(),
              want[i],
              want[i].to_bits()
            );
          }
        }
      }
      // Exercise public `finish` dispatch including non-AVX-512 epilogue fallback.
      let mut via_dispatch = c_init.clone();
      let mut via_avx2 = c_init;
      super::finish(&mut via_dispatch, &acc, &bias_mix, Epilogue::Gelu);
      // SAFETY: `avx512f()` implies AVX2+FMA.
      unsafe { super::finish_avx2(&mut via_avx2, &acc, &bias_mix, Epilogue::Gelu) };
      for i in 0..len {
        assert_eq!(via_dispatch[i].to_bits(), via_avx2[i].to_bits(), "gelu len={len} i={i}");
      }
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[test]
  fn pack_q8_f32_f16c_matches_avx2_and_scalar_bit_exact() {
    if !crate::cpu::x86::avx2_f16c() {
      return;
    }
    let scales: [f32; 22] = [
      0.0,
      -0.0,
      0.125,
      -0.125,
      1.0 / 3.0,
      1e-7,
      -1e-7,
      1e-5,
      -1e-5,
      510.0,
      -510.0,
      510.99,
      511.0,
      511.5,
      -511.5,
      600.0,
      -600.0,
      1e5,
      -1e5,
      f32::INFINITY,
      f32::NEG_INFINITY,
      f32::NAN,
    ];
    let n = super::NR;
    let blocks = scales.len() * 2;
    let k = blocks * 32;
    let mut q = vec![0i8; n * k];
    let mut d = vec![0.0f32; n * blocks];
    for row in 0..n {
      for blk in 0..blocks {
        // First half: identical scale across all 4 rows in each group (hits fast F16C path for
        // every in-range scale); second half: mixed scales across rows (hits fallback path too).
        d[row * blocks + blk] = if blk < scales.len() {
          scales[blk]
        } else {
          scales[(blk - scales.len() + row) % scales.len()]
        };
        for i in 0..32 {
          q[row * k + blk * 32 + i] = ((row * 32 + i) as u8) as i8;
        }
      }
    }
    let q8 = super::Q8 { k, q, d };
    let mut got = vec![0.0f32; k * super::NR];
    let mut want = vec![0.0f32; k * super::NR];
    // SAFETY: full 16-row panel is in bounds and `avx2_f16c()` was checked above.
    unsafe {
      super::x86::pack_q8_f32_f16c(&q8, 0, &mut got);
      super::x86::pack_q8_f32_avx2(&q8, 0, &mut want);
    }
    for j in 0..super::NR {
      for kk in 0..k {
        let idx = kk * super::NR + j;
        let g = got[idx];
        let w = want[idx];
        let s = super::to_half(q8.q[j * k + kk] as f32 * q8.d[j * blocks + kk / 32]);
        assert_eq!(g.to_bits(), w.to_bits(), "avx2 mismatch j={j} kk={kk}: {g:e} vs {w:e}");
        if s.is_nan() {
          assert!(g.is_nan(), "scalar mismatch j={j} kk={kk}: expected NaN, got {g:e}");
        } else {
          assert_eq!(g.to_bits(), s.to_bits(), "scalar mismatch j={j} kk={kk}: {g:e} vs {s:e}");
        }
      }
    }
  }
}
