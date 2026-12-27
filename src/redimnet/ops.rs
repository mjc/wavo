// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::model::{
  AstpScratch, LN_EPS, LayerNorm, Linear, N_HEAD, POOL_EPS, ResBlock, Stage, Stem, TcScratch,
  TimeContext,
};
use crate::cpu;
use crate::gpu::Epilogue;

pub(super) fn span_3(k: usize, f: usize) -> (usize, usize, usize) {
  match k {
    0 => (1, 0, f.saturating_sub(1)),
    1 => (0, 0, f),
    _ => (0, 1, f.saturating_sub(1)),
  }
}

/// Aggregates skip outputs for a band starting at full-rate frame `start`, avoiding a
/// separate zero-fill pass by initializing from `outs[0]`.
pub(super) fn aggregate_stages(
  outs: &[&[f32]],
  weights: &[f32],
  start: usize,
  cf: usize,
  dst: &mut [f32],
  parallel: bool,
) {
  let band = (dst.len() / cf / (cpu::threads() * 2)).clamp(4, 64);
  let run = |(bi, dst_band): (usize, &mut [f32])| {
    let fr0 = start + bi * band;
    let rows = dst_band.len() / cf;
    let w0 = &weights[..cf];
    let s0 = &outs[0][fr0 * cf..][..rows * cf];
    for r in 0..rows {
      let drow = &mut dst_band[r * cf..(r + 1) * cf];
      let srow = &s0[r * cf..(r + 1) * cf];
      for ((d, &s), &w) in drow.iter_mut().zip(srow).zip(w0) {
        *d = s * w;
      }
    }
    for (j, prev) in outs.iter().enumerate().skip(1) {
      let w = &weights[j * cf..(j + 1) * cf];
      // Read the original row for each nearest-neighbor repeat instead of storing
      // full-rate copies of the downsampled stages for the entire clip.
      let stride = outs[0].len() / prev.len();
      for r in 0..rows {
        let drow = &mut dst_band[r * cf..(r + 1) * cf];
        let src = (fr0 + r) / stride;
        let srow = &prev[src * cf..][..cf];
        for ((d, &s), &wv) in drow.iter_mut().zip(srow).zip(w) {
          *d += s * wv;
        }
      }
    }
  };
  if parallel {
    cpu::par_each(dst.chunks_mut(band * cf).enumerate(), || (), |_, item| run(item));
  } else {
    dst.chunks_mut(band * cf).enumerate().for_each(run);
  }
}

/// `[T][F][C]` -> `[T][C * F]` (PyTorch `to1d`: channel outer, frequency inner).
pub(super) fn to1d_into(x: &[f32], t: usize, f: usize, c: usize, out: &mut [f32]) {
  let cf = c * f;
  for fr in 0..t {
    let src = &x[fr * cf..(fr + 1) * cf];
    let dst = &mut out[fr * cf..(fr + 1) * cf];
    for fi in 0..f {
      let srow = &src[fi * c..(fi + 1) * c];
      for ci in 0..c {
        dst[ci * f + fi] = srow[ci];
      }
    }
  }
}

#[cfg(test)]
pub(super) fn to1d(x: &[f32], t: usize, f: usize, c: usize) -> Vec<f32> {
  let mut out = vec![0.0f32; t * c * f];
  to1d_into(x, t, f, c, &mut out);
  out
}

/// `[T][C * F]` -> `[T][F][C]` (inverse of `to1d`, used in unit tests).
#[cfg(test)]
pub(super) fn to2d(x: &[f32], t: usize, f: usize, c: usize) -> Vec<f32> {
  let cf = c * f;
  let mut out = vec![0.0f32; t * cf];
  for fr in 0..t {
    let src = &x[fr * cf..(fr + 1) * cf];
    let dst = &mut out[fr * cf..(fr + 1) * cf];
    for ci in 0..c {
      let srow = &src[ci * f..(ci + 1) * f];
      for fi in 0..f {
        dst[fi * c + ci] = srow[fi];
      }
    }
  }
  out
}

pub(super) fn layernorm_last(x: &mut [f32], dim: usize, ln: &LayerNorm) {
  let inv = 1.0 / dim as f32;
  for row in x.chunks_exact_mut(dim) {
    let mean = row.iter().sum::<f32>() * inv;
    let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv;
    let rstd = 1.0 / (var + LN_EPS).sqrt();
    for ((v, &w), &b) in row.iter_mut().zip(&ln.w).zip(&ln.b) {
      *v = (*v - mean) * rstd * w + b;
    }
  }
}

pub(super) fn affine_last(x: &mut [f32], dim: usize, scale: &[f32], shift: &[f32]) {
  for row in x.chunks_exact_mut(dim) {
    for ((v, &s), &b) in row.iter_mut().zip(scale).zip(shift) {
      *v = *v * s + b;
    }
  }
}

pub(super) fn linear_one(x: &[f32], lin: &Linear) -> Vec<f32> {
  let mut out = vec![0.0f32; lin.out_dim];
  cpu::gemm::product_bias(
    x,
    &lin.w,
    &lin.b,
    &mut out,
    cpu::gemm::ProductBiasArgs {
      lda: lin.in_dim,
      m: 1,
      n: lin.out_dim,
      k: lin.in_dim,
      ldc: lin.out_dim,
      epilogue: Epilogue::Bias,
    },
  );
  out
}

fn linear_chunk(n: usize) -> usize {
  let mr = cpu::gemm::MR;
  (n / (cpu::threads() * 2)).next_multiple_of(mr).clamp(mr * 2, mr * 16)
}

pub(super) fn linear_seq_into(x: &[f32], lin: &Linear, out: &mut [f32], parallel: bool) {
  let n = x.len() / lin.in_dim;
  let chunk = linear_chunk(n);
  let run = |(xc, oc): (&[f32], &mut [f32])| {
    let rows = xc.len() / lin.in_dim;
    cpu::gemm::product_bias(
      xc,
      &lin.w,
      &lin.b,
      oc,
      cpu::gemm::ProductBiasArgs {
        lda: lin.in_dim,
        m: rows,
        n: lin.out_dim,
        k: lin.in_dim,
        ldc: lin.out_dim,
        epilogue: Epilogue::Bias,
      },
    );
  };
  let items = x.chunks(chunk * lin.in_dim).zip(out.chunks_mut(chunk * lin.out_dim));
  if parallel {
    cpu::par_each(items, || (), |_, item| run(item));
  } else {
    items.for_each(run);
  }
}

#[derive(Clone, Copy)]
pub(super) struct FrameGrid {
  pub(super) t: usize,
  pub(super) f: usize,
}

pub(super) fn conv2d_same_1_to_c(
  spec: &[f32],
  grid: FrameGrid,
  stem: &Stem,
  out_c: usize,
  out: &mut [f32],
  parallel: bool,
) {
  let (t, f) = (grid.t, grid.f);
  let (w, b) = (stem.w.as_slice(), stem.b.as_slice());
  let fc = f * out_c;
  let band = (t / (cpu::threads() * 2)).clamp(4, 32);
  let run = |(bi, dst_band): (usize, &mut [f32])| {
    let fr0 = bi * band;
    let rows = dst_band.len() / fc;
    for r in 0..rows {
      let fr = fr0 + r;
      let dst_row = &mut dst_band[r * fc..(r + 1) * fc];
      for dst in dst_row.chunks_exact_mut(out_c) {
        dst.copy_from_slice(b);
      }
      for kt in 0..3usize {
        let st = fr as isize + kt as isize - 1;
        if st < 0 || st >= t as isize {
          continue;
        }
        let spec_row = &spec[st as usize * f..][..f];
        for kf in 0..3usize {
          let (f_start, s_start, len) = span_3(kf, f);
          let wk = &w[(kf * 3 + kt) * out_c..][..out_c];
          for i in 0..len {
            let v = spec_row[s_start + i];
            let dst = &mut dst_row[(f_start + i) * out_c..][..out_c];
            for (d, &wv) in dst.iter_mut().zip(wk) {
              *d += v * wv;
            }
          }
        }
      }
    }
  };
  if parallel {
    cpu::par_each(out.chunks_mut(band * fc).enumerate(), || (), |_, item| run(item));
  } else {
    out.chunks_mut(band * fc).enumerate().for_each(run);
  }
}

pub(super) fn conv2d_down(
  x: &[f32],
  t_out: usize,
  st: &Stage,
  out: &mut [f32],
  patch: &mut Vec<f32>,
  parallel: bool,
) {
  let (f_in, in_c, f_out, out_c, kf, kt) = (st.in_f, st.in_c, st.out_f, st.hc, st.kf, st.kt);
  let (w_packed, b) = (st.down_w.as_slice(), st.down_b.as_slice());
  let n_out = t_out * f_out;
  let k_total = kf * kt * in_c;
  let chunk = linear_chunk(n_out);
  let run = |patch: &mut Vec<f32>, (ci, dst): (usize, &mut [f32])| {
    let idx0 = ci * chunk;
    let count = dst.len() / out_c;
    patch.resize(count * k_total, 0.0);
    for i in 0..count {
      let idx = idx0 + i;
      let ot = idx / f_out;
      let of = idx % f_out;
      let prow = &mut patch[i * k_total..(i + 1) * k_total];
      for df in 0..kf {
        let sf = of * kf + df;
        for dt in 0..kt {
          let st = ot * kt + dt;
          let src = &x[(st * f_in + sf) * in_c..][..in_c];
          let tap = df * kt + dt;
          prow[tap * in_c..(tap + 1) * in_c].copy_from_slice(src);
        }
      }
    }
    cpu::gemm::product_bias(
      patch,
      w_packed,
      b,
      dst,
      cpu::gemm::ProductBiasArgs {
        lda: k_total,
        m: count,
        n: out_c,
        k: k_total,
        ldc: out_c,
        epilogue: Epilogue::Bias,
      },
    );
  };
  if parallel {
    cpu::par_each(out.chunks_mut(chunk * out_c).enumerate(), Vec::<f32>::new, run);
  } else {
    for item in out.chunks_mut(chunk * out_c).enumerate() {
      run(patch, item);
    }
  }
}

/// Computes 3x3 depthwise convolution for frames starting at `fr0` into `out` (`[rows][f][c]`).
fn dwconv3x3_rows(x: &[f32], t: usize, f: usize, c: usize, w: &[f32], fr0: usize, out: &mut [f32]) {
  let fc = f * c;
  let rows = out.len() / fc;
  for r in 0..rows {
    let fr = fr0 + r;
    let dst_row = &mut out[r * fc..(r + 1) * fc];
    dst_row.fill(0.0);
    for dt in 0..3usize {
      let st = fr as isize + dt as isize - 1;
      if st < 0 || st >= t as isize {
        continue;
      }
      let src_t = &x[st as usize * fc..][..fc];
      for df in 0..3usize {
        let wk = &w[(df * 3 + dt) * c..][..c];
        let (f_start, s_start, len) = span_3(df, f);
        for i in 0..len {
          let dst = &mut dst_row[(f_start + i) * c..][..c];
          let src = &src_t[(s_start + i) * c..][..c];
          for ((d, &sv), &wv) in dst.iter_mut().zip(src).zip(wk) {
            *d += sv * wv;
          }
        }
      }
    }
  }
}

/// Fuses each depthwise 3x3 conv with its following pointwise 1x1 conv over frame bands so
/// intermediate activations stay L1/L2-resident and each ResBlock uses two parallel barriers when
/// `parallel` is true, or runs inline reusing `patch` and `tmp` when false.
pub(super) fn run_resblock(
  h: &mut [f32],
  mid: &mut [f32],
  grid: FrameGrid,
  blk: &ResBlock,
  patch: &mut Vec<f32>,
  tmp: &mut Vec<f32>,
  parallel: bool,
) {
  let (t, f) = (grid.t, grid.f);
  let c = blk.hc;
  let fc = f * c;
  let band = (t / (cpu::threads() * 2)).clamp(2, 8);
  let run1 = |patch: &mut Vec<f32>, (bi, oc): (usize, &mut [f32])| {
    let fr0 = bi * band;
    let t_rows = oc.len() / fc;
    let n_rows = t_rows * f;
    patch.resize(oc.len(), 0.0);
    dwconv3x3_rows(h, t, f, c, &blk.dw1, fr0, patch);
    cpu::gemm::product_bias(
      patch,
      &blk.pw1.w,
      &blk.pw1.b,
      oc,
      cpu::gemm::ProductBiasArgs {
        lda: c,
        m: n_rows,
        n: c,
        k: c,
        ldc: c,
        epilogue: Epilogue::Relu,
      },
    );
    for row in oc.chunks_exact_mut(c) {
      for ((v, &sc), &sh) in row.iter_mut().zip(&blk.bn1_scale).zip(&blk.bn1_shift) {
        *v = *v * sc + sh;
      }
    }
  };
  if parallel {
    cpu::par_each(mid.chunks_mut(band * fc).enumerate(), Vec::<f32>::new, run1);
  } else {
    for item in mid.chunks_mut(band * fc).enumerate() {
      run1(patch, item);
    }
  }
  let run2 = |patch: &mut Vec<f32>, tmp: &mut Vec<f32>, (bi, hc): (usize, &mut [f32])| {
    let fr0 = bi * band;
    let t_rows = hc.len() / fc;
    let n_rows = t_rows * f;
    patch.resize(hc.len(), 0.0);
    tmp.resize(hc.len(), 0.0);
    dwconv3x3_rows(mid, t, f, c, &blk.dw2, fr0, patch);
    cpu::gemm::product_bias(
      patch,
      &blk.pw2.w,
      &blk.pw2.b,
      tmp,
      cpu::gemm::ProductBiasArgs {
        lda: c,
        m: n_rows,
        n: c,
        k: c,
        ldc: c,
        epilogue: Epilogue::Bias,
      },
    );
    for (dst, &v) in hc.iter_mut().zip(tmp.iter()) {
      *dst = (*dst + v).max(0.0);
    }
  };
  if parallel {
    cpu::par_each(
      h.chunks_mut(band * fc).enumerate(),
      || (Vec::<f32>::new(), Vec::<f32>::new()),
      |(p, tbuf), item| run2(p, tbuf, item),
    );
  } else {
    for item in h.chunks_mut(band * fc).enumerate() {
      run2(patch, tmp, item);
    }
  }
}

pub(super) fn gelu_exact(x: f32) -> f32 {
  // Exact erf approximation (max abs error < 1.5e-7) to avoid libm erf dependency portability
  // issues.
  let z = x * std::f32::consts::FRAC_1_SQRT_2;
  let s = z.signum();
  let az = z.abs();
  let t = 1.0 / (1.0 + 0.3275911 * az);
  let poly =
    ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_8) * t - 0.284_496_72) * t + 0.254_829_6) * t;
  let erf = s * (1.0 - poly * (-az * az).exp());
  0.5 * x * (1.0 + erf)
}

fn gelu_new(x: f32) -> f32 {
  let c = (2.0f32 / std::f32::consts::PI).sqrt();
  0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
}

pub(super) fn run_tc(
  x: &mut [f32],
  t: usize,
  tc: &TimeContext,
  sc: &mut TcScratch,
  exp: &mut [f32],
  parallel: bool,
) {
  let dim = tc.red.out_dim;
  let td = t * dim;
  sc.h.resize(td, 0.0);
  sc.dw.resize(td, 0.0);
  sc.pw.resize(td, 0.0);
  sc.q.resize(td, 0.0);
  sc.k.resize(td, 0.0);
  sc.v.resize(td, 0.0);
  sc.ctx.resize(td, 0.0);
  let (h, dw, pw, q, k, v, ctx, scores_sc) = (
    &mut sc.h[..td],
    &mut sc.dw[..td],
    &mut sc.pw[..td],
    &mut sc.q[..td],
    &mut sc.k[..td],
    &mut sc.v[..td],
    &mut sc.ctx[..td],
    &mut sc.scores,
  );

  linear_seq_into(x, &tc.red, h, parallel);
  layernorm_last(h, dim, &tc.ln);

  let tc_band = (t / (cpu::threads() * 2)).clamp(4, 64);
  for cx in &tc.cx {
    let half = cx.k / 2;
    let h_ref: &[f32] = h;
    let run_cx = |(bi, dw_band): (usize, &mut [f32])| {
      let fr0 = bi * tc_band;
      let rows = dw_band.len() / dim;
      for r in 0..rows {
        let fr = fr0 + r;
        let dst = &mut dw_band[r * dim..(r + 1) * dim];
        dst.copy_from_slice(&cx.dwb);
        for ki in 0..cx.k {
          let st = fr as isize + ki as isize - half as isize;
          if st < 0 || st >= t as isize {
            continue;
          }
          let src = &h_ref[st as usize * dim..][..dim];
          let wk = &cx.dw[ki * dim..][..dim];
          for ((d, &sv), &wv) in dst.iter_mut().zip(src).zip(wk) {
            *d += sv * wv;
          }
        }
        for d in dst {
          *d = gelu_exact(*d);
        }
      }
    };
    if parallel {
      cpu::par_each(dw.chunks_mut(tc_band * dim).enumerate(), || (), |_, item| run_cx(item));
    } else {
      dw.chunks_mut(tc_band * dim).enumerate().for_each(run_cx);
    }
    linear_seq_into(dw, &cx.pw, pw, parallel);
    for (hv, &pv) in h.iter_mut().zip(pw.iter()) {
      *hv += pv;
    }
  }

  // Post-LN TransformerEncoderLayer (4 heads, non-causal), parallelized across query frames.
  let att = &tc.att;
  linear_seq_into(h, &att.q, q, parallel);
  linear_seq_into(h, &att.k, k, parallel);
  linear_seq_into(h, &att.v, v, parallel);
  let hd = dim / N_HEAD;
  let scale = (hd as f32).powf(-0.5);
  let (q_ref, k_ref, v_ref): (&[f32], &[f32], &[f32]) = (q, k, v);
  let run_att = |scores: &mut Vec<f32>, (bi, ctx_band): (usize, &mut [f32])| {
    scores.resize(t, 0.0);
    let qt0 = bi * tc_band;
    let rows = ctx_band.len() / dim;
    for r in 0..rows {
      let qt = qt0 + r;
      let ctx_row = &mut ctx_band[r * dim..(r + 1) * dim];
      for hi in 0..N_HEAD {
        let off = hi * hd;
        let qh = &q_ref[qt * dim + off..][..hd];
        let mut mx = f32::NEG_INFINITY;
        for (kt, sslot) in scores.iter_mut().enumerate() {
          let kh = &k_ref[kt * dim + off..][..hd];
          let s = cpu::dot(qh, kh) * scale;
          *sslot = s;
          if s > mx {
            mx = s;
          }
        }
        let mut sum = 0.0f32;
        for sslot in scores.iter_mut() {
          *sslot = (*sslot - mx).exp();
          sum += *sslot;
        }
        let inv = 1.0 / sum;
        let dst = &mut ctx_row[off..][..hd];
        dst.fill(0.0);
        for (kt, &sval) in scores.iter().enumerate() {
          let p = sval * inv;
          let vh = &v_ref[kt * dim + off..][..hd];
          for (d, &vv) in dst.iter_mut().zip(vh) {
            *d += p * vv;
          }
        }
      }
    }
  };
  if parallel {
    cpu::par_each(ctx.chunks_mut(tc_band * dim).enumerate(), Vec::<f32>::new, run_att);
  } else {
    for item in ctx.chunks_mut(tc_band * dim).enumerate() {
      run_att(scores_sc, item);
    }
  }
  linear_seq_into(ctx, &att.o, pw, parallel);
  for (hv, &av) in h.iter_mut().zip(pw.iter()) {
    *hv += av;
  }
  layernorm_last(h, dim, &att.ln1);

  linear_seq_into(h, &att.ff1, dw, parallel);
  let run_gelu = |chunk: &mut [f32]| {
    for fv in chunk {
      *fv = gelu_new(*fv);
    }
  };
  if parallel {
    cpu::par_each(dw.chunks_mut(tc_band * dim), || (), |_, chunk| run_gelu(chunk));
  } else {
    dw.chunks_mut(tc_band * dim).for_each(run_gelu);
  }
  linear_seq_into(dw, &att.ff2, pw, parallel);
  for (hv, &fv) in h.iter_mut().zip(pw.iter()) {
    *hv += fv;
  }
  layernorm_last(h, dim, &att.ln2);

  linear_seq_into(h, &tc.exp, exp, parallel);
  for (xv, &ev) in x.iter_mut().zip(exp.iter()) {
    *xv += ev;
  }
}

pub(super) fn astp_pool(
  x: &[f32],
  t: usize,
  dim: usize,
  l1: &Linear,
  l2: &Linear,
  sc: &mut AstpScratch,
  parallel: bool,
) {
  // Row-major mean/std passes avoid strided column reads over `[t][dim]`.
  sc.sum_x.resize(dim, 0.0);
  sc.sum_x.fill(0.0);
  for row in x.chunks_exact(dim) {
    for (s, &v) in sc.sum_x.iter_mut().zip(row) {
      *s += v as f64;
    }
  }
  let inv_t = 1.0 / t as f64;
  for s in &mut sc.sum_x {
    *s *= inv_t;
  }
  sc.ctx_mean.resize(dim, 0.0);
  for (dst, &m) in sc.ctx_mean.iter_mut().zip(&sc.sum_x) {
    *dst = m as f32;
  }
  sc.ctx_std.resize(dim, 0.0);
  if t > 1 {
    sc.var_sum.resize(dim, 0.0);
    sc.var_sum.fill(0.0);
    for row in x.chunks_exact(dim) {
      for ((vs, &v), &m) in sc.var_sum.iter_mut().zip(row).zip(&sc.sum_x) {
        let diff = v as f64 - m;
        *vs += diff * diff;
      }
    }
    let inv_tm1 = 1.0 / (t - 1) as f64;
    for (dst, &vs) in sc.ctx_std.iter_mut().zip(&sc.var_sum) {
      *dst = ((vs * inv_tm1) as f32 + POOL_EPS).sqrt();
    }
  } else {
    sc.ctx_std.fill(POOL_EPS.sqrt());
  }

  let chunk = linear_chunk(t);
  let in_dim = dim * 3;
  sc.logits.resize(t * dim, 0.0);
  let (ctx_mean, ctx_std, logits, x_chunk_sc, h_chunk_sc) = (
    &sc.ctx_mean[..dim],
    &sc.ctx_std[..dim],
    &mut sc.logits[..t * dim],
    &mut sc.x_chunk,
    &mut sc.h_chunk,
  );
  let run_logits =
    |x_chunk: &mut Vec<f32>, h_chunk: &mut Vec<f32>, (src, dst): (&[f32], &mut [f32])| {
      let n = src.len() / dim;
      x_chunk.resize(n * in_dim, 0.0);
      for (fr, row) in x_chunk.chunks_exact_mut(in_dim).enumerate() {
        row[..dim].copy_from_slice(&src[fr * dim..(fr + 1) * dim]);
        row[dim..2 * dim].copy_from_slice(ctx_mean);
        row[2 * dim..].copy_from_slice(ctx_std);
      }
      h_chunk.resize(n * l1.out_dim, 0.0);
      cpu::gemm::product_bias(
        x_chunk,
        &l1.w,
        &l1.b,
        h_chunk,
        cpu::gemm::ProductBiasArgs {
          lda: l1.in_dim,
          m: n,
          n: l1.out_dim,
          k: l1.in_dim,
          ldc: l1.out_dim,
          epilogue: Epilogue::Bias,
        },
      );
      for hv in h_chunk.iter_mut() {
        *hv = hv.tanh();
      }
      cpu::gemm::product_bias(
        h_chunk,
        &l2.w,
        &l2.b,
        dst,
        cpu::gemm::ProductBiasArgs {
          lda: l2.in_dim,
          m: n,
          n: l2.out_dim,
          k: l2.in_dim,
          ldc: l2.out_dim,
          epilogue: Epilogue::Bias,
        },
      );
    };
  let items = x.chunks(chunk * dim).zip(logits.chunks_mut(chunk * dim));
  if parallel {
    cpu::par_each(
      items,
      || (Vec::<f32>::new(), Vec::<f32>::new()),
      |(xc, hc), item| run_logits(xc, hc, item),
    );
  } else {
    for item in items {
      run_logits(x_chunk_sc, h_chunk_sc, item);
    }
  }

  // Row-major softmax + weighted stats: compute `exp()` once per entry instead of twice.
  sc.mx.resize(dim, f32::NEG_INFINITY);
  sc.mx.fill(f32::NEG_INFINITY);
  for row in logits.chunks_exact(dim) {
    for (m, &v) in sc.mx.iter_mut().zip(row) {
      if v > *m {
        *m = v;
      }
    }
  }
  sc.exp_sum.resize(dim, 0.0);
  sc.exp_sum.fill(0.0);
  for row in logits.chunks_exact_mut(dim) {
    for ((e, &m), s) in row.iter_mut().zip(&sc.mx).zip(sc.exp_sum.iter_mut()) {
      let ev = (*e - m).exp();
      *e = ev;
      *s += ev as f64;
    }
  }
  sc.w_mean.resize(dim, 0.0);
  sc.w_mean.fill(0.0);
  sc.w_sq.resize(dim, 0.0);
  sc.w_sq.fill(0.0);
  for (lrow, xrow) in logits.chunks_exact(dim).zip(x.chunks_exact(dim)) {
    for (((&e, &v), m), sq) in
      lrow.iter().zip(xrow).zip(sc.w_mean.iter_mut()).zip(sc.w_sq.iter_mut())
    {
      let w = e as f64;
      let vf = v as f64;
      *m += w * vf;
      *sq += w * vf * vf;
    }
  }
  sc.stats.resize(dim * 2, 0.0);
  for d in 0..dim {
    let inv = 1.0 / sc.exp_sum[d];
    let mean = sc.w_mean[d] * inv;
    let var = (sc.w_sq[d] * inv - mean * mean).max(POOL_EPS as f64);
    sc.stats[d] = mean as f32;
    sc.stats[dim + d] = var.sqrt() as f32;
  }
}
