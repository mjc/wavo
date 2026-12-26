// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::kernel::{Kernel, SgPair};
use super::super::tiers::{GemmWeight, MetalGemm, OverflowGuard};
use super::super::{
  Buffer, Channels, Epilogue, Linear, Pipeline, PortableGemm, StackedLinear, kernels,
};
use super::{CopyColsArgs, Pass};

/// Dispatch specification for a compact kernel that spills overflowing workgroups to an indirect
/// exact fallback pass and resets the indirect args afterward.
pub(in crate::gpu) struct OverflowDispatch<'a> {
  pub(in crate::gpu) main: &'a Pipeline,
  pub(in crate::gpu) main_bgl: &'a wgpu::BindGroupLayout,
  pub(in crate::gpu) exact: &'a Pipeline,
  pub(in crate::gpu) exact_bgl: &'a wgpu::BindGroupLayout,
  pub(in crate::gpu) buffers: [&'a Buffer; 5],
  pub(in crate::gpu) guard: &'a OverflowGuard,
  pub(in crate::gpu) params: &'a kernels::GemmCompactParams,
  pub(in crate::gpu) grid: [usize; 3],
}

struct GemvBatchArgs {
  m: usize,
  out_n: usize,
  wgs: usize,
  mode: u32,
  alpha: f32,
}

/// Destination buffer, split-projection scratch buffer, row stride, and row count shared by
/// [`Pass::gemm_stacked`], `Pass::gemv_batch_stacked`, and [`Pass::gemv_batch_rms_stacked`].
#[derive(Clone, Copy)]
pub(crate) struct StackedOut<'a> {
  pub dst: &'a Buffer,
  pub scratch: &'a Buffer,
  pub stride: usize,
  pub rows: usize,
}

/// RMSNorm epsilon and fused SwiGLU flag shared by [`Pass::gemv_rms`] and
/// [`Pass::gemv_batch_rms`].
#[derive(Clone, Copy)]
pub(crate) struct GemvRmsArgs {
  pub eps: f32,
  pub swiglu: bool,
}

impl Pass<'_> {
  /// `c = epilogue(a·Wᵀ + b)` for `m` rows of `a`.
  pub fn gemm(&mut self, a: &Buffer, l: &Linear, c: &Buffer, m: usize, epilogue: Epilogue) {
    let gpu = self.gpu;
    let [mode, alpha_bits] = epilogue.params();
    let params = kernels::GemmParams {
      m: m as u32,
      n: l.cols as u32,
      k: l.k as u32,
      mode,
      alpha: f32::from_bits(alpha_bits),
      dual: l.dual as u32,
      offset: 0,
      src_k: l.src_k as u32,
    };
    // Quantized types read scales; F32 and F16 bind the bias in their place.
    let weight = l.weight.buffer();
    let scales = l.weight.scales().unwrap_or(&l.bias);
    let ty = l.weight.kind();
    if l.fits_f16 {
      match &gpu.fast.metal_gemm {
        Some(MetalGemm::Tensor(t)) => {
          // The tensor GEMM reads a as f16 from device memory (k is a multiple of 32 by `linear`).
          let (h, n4) = (gpu.halves(m * l.k), m * l.k / 4);
          let cast_bind = kernels::CastBind { a, h: &h };
          let cast_params = kernels::CastParams { n4: n4 as u32 };
          let cast_grid = [n4.div_ceil(256).min(65535) as u32, 1, 1];
          self.dispatch_typed_shared::<kernels::Cast>(
            &t.cast,
            &t.cast_abi.bgl,
            &cast_bind,
            &cast_params,
            cast_grid,
          );
          let grid = [(l.n / 64) as u32, m.div_ceil(128) as u32, 1];
          let bind = kernels::GemmBind { a4: &h, norm_w4: &l.bias, c, w2: weight, scales };
          return self.dispatch_typed_shared::<kernels::Gemm>(
            t.gemm.get(ty),
            &gpu.gemm_abi.bgl,
            &bind,
            &params,
            grid,
          );
        }
        Some(MetalGemm::Simd(k)) => {
          // `gemm_simd.metal` exports only F32, F16 and Q8_0: others fall through below.
          if let Some(pipe) = k.get(ty) {
            let bind = kernels::GemmBind { a4: a, norm_w4: &l.bias, c, w2: weight, scales };
            let grid = [m.div_ceil(32) as u32, (l.n / 64) as u32, 1];
            return self.dispatch_typed_shared::<kernels::Gemm>(
              pipe,
              &gpu.gemm_abi.bgl,
              &bind,
              &params,
              grid,
            );
          }
        }
        None => {}
      }
      let bind = kernels::GemmBind { a4: a, norm_w4: &l.bias, c, w2: weight, scales };
      if let Some((k, grid)) = gpu.fast_gemm(l, m) {
        return self.dispatch_typed_shared::<kernels::Gemm>(
          k,
          &gpu.gemm_abi.bgl,
          &bind,
          &params,
          grid.map(|v| v as u32),
        );
      }
      match &gpu.kernels.gemm {
        PortableGemm::F16Compact(g) => {
          if let Some(guard) = &gpu.compact_ovf {
            let grid = [l.n.div_ceil(64), m.div_ceil(64), 1];
            if OverflowGuard::can_track(grid)
              && let Some((pipe, main_bgl)) = g.get_or_init(&gpu.device, ty)
              && let Some((ex_pipe, exact_bgl)) = g.exact.get_or_init(&gpu.device, ty)
            {
              let compact = params.compact();
              return self.run_guarded(OverflowDispatch {
                main: pipe,
                main_bgl,
                exact: ex_pipe,
                exact_bgl,
                buffers: [a, &l.bias, c, weight, scales],
                guard,
                params: &compact,
                grid,
              });
            }
          }
        }
        PortableGemm::F16(_) => {
          if let Some((pipe, bgl, grid)) = gpu.kernels.gemm.pick_pipe(&gpu.device, l, m) {
            let compact = params.compact();
            let grid = grid.map(|v| v as u32);
            match ty {
              GemmWeight::Q8_0 => {
                let qb = kernels::GemmF16Q8Bind {
                  a4: a,
                  bias: &l.bias,
                  c,
                  w2: weight,
                  scales_u32: scales,
                };
                return self
                  .dispatch_typed_shared::<kernels::GemmF16Q8>(pipe, bgl, &qb, &compact, grid);
              }
              GemmWeight::F16 => {
                let fb = kernels::GemmF16F16Bind { a4: a, bias: &l.bias, c, wf16: weight };
                return self
                  .dispatch_typed_shared::<kernels::GemmF16F16>(pipe, bgl, &fb, &compact, grid);
              }
              GemmWeight::F32 => {
                let fb = kernels::GemmF16F32Bind { a4: a, bias: &l.bias, c, wf32: weight };
                return self
                  .dispatch_typed_shared::<kernels::GemmF16F32>(pipe, bgl, &fb, &compact, grid);
              }
              _ => unreachable!("F16Gemm only handles Q8_0/F16/F32"),
            }
          }
        }
        PortableGemm::F32(_) => {
          if let Some((pipe, bgl, grid)) = gpu.kernels.gemm.pick_pipe(&gpu.device, l, m) {
            return self.dispatch_typed_shared::<kernels::Gemm>(
              pipe,
              bgl,
              &bind,
              &params,
              grid.map(|v| v as u32),
            );
          }
        }
      }
    }
    let bind = kernels::GemmBind { a4: a, norm_w4: &l.bias, c, w2: weight, scales };
    let (pipe, bgl, grid) = gpu.kernels.dispatch_wide(&gpu.device, &gpu.gemm_abi, l, m);
    self.dispatch_typed_shared::<kernels::Gemm>(pipe, bgl, &bind, &params, grid.map(|v| v as u32));
  }

  /// Dispatches a compact kernel followed by an indirect exact fallback and indirect-args reset.
  pub(in crate::gpu) fn run_guarded(&mut self, d: OverflowDispatch<'_>) {
    let b = d.buffers;
    let main_bufs = [b[0], b[1], b[2], b[3], b[4], &d.guard.ind, &d.guard.bits];
    self.run_with_bytes(
      d.main,
      d.main_bgl,
      &main_bufs,
      bytemuck::bytes_of(d.params),
      d.grid.map(|v| v as u32),
    );
    let exact_bufs = [b[0], b[1], b[2], b[3], b[4], &d.guard.bits];
    let bg = if let Some(bg) = self.groups.get(d.exact_bgl, &exact_bufs) {
      bg
    } else {
      let bg = Self::bind_group_with_layout(&self.gpu.device, d.exact_bgl, &exact_bufs);
      self.groups.insert(d.exact_bgl.clone(), &exact_bufs, bg)
    };
    self.last_pipeline = Some(std::ptr::from_ref(&d.guard.reset));
    let pass = self.pass.as_mut().unwrap();
    pass.set_pipeline(d.exact);
    pass.set_bind_group(0, bg, &[]);
    pass.set_immediates(0, bytemuck::bytes_of(d.params));
    pass.dispatch_workgroups_indirect(&d.guard.ind, 0);
    pass.set_pipeline(&d.guard.reset);
    pass.set_bind_group(0, &d.guard.reset_bg, &[]);
    pass.dispatch_workgroups(1, 1, 1);
  }

  /// `c[offset..]` = `epilogue(a·Wᵀ + b)` for one row `a`, W not rounded to f16.
  pub fn gemv(&mut self, a: &Buffer, l: &Linear, c: &Buffer, epilogue: Epilogue, offset: usize) {
    let [mode, alpha_bits] = epilogue.params();
    let params = kernels::GemmParams {
      m: 1,
      n: l.cols as u32,
      k: l.k as u32,
      mode,
      alpha: f32::from_bits(alpha_bits),
      dual: 0,
      offset: offset as u32,
      src_k: l.src_k as u32,
    };
    let bind = kernels::GemmBind {
      a4: a,
      norm_w4: &l.bias,
      c,
      w2: l.weight.buffer(),
      scales: l.weight.scales().unwrap_or(&l.bias),
    };
    let dec = self.gpu.decoder();
    let kind = l.weight.kind();
    let on_reject = |r| self.gpu.record_lazy_rejected(r);
    let (k, grid) =
      if kind.is_kquant() && l.k.is_multiple_of(256) && l.cols.is_multiple_of(32) && l.src_k == 0 {
        let kq = kernels::KQuant::from_weight(kind);
        (
          dec.gemvs.get_pair(&self.gpu.device, &dec.gemvs.kquant, kq, on_reject),
          [l.cols as u32 / 32, 1, 1],
        )
      } else if l.cols <= 8192 && l.k >= 512 {
        (
          dec.gemvs.get_pair(&self.gpu.device, &dec.gemvs.wide, kind, on_reject),
          [l.cols as u32, 1, 1],
        )
      } else {
        (
          dec.gemvs.get_pair(&self.gpu.device, &dec.gemvs.plain, kind, on_reject),
          [l.cols as u32 / 8, 1, 1],
        )
      };
    self.dispatch_typed_shared::<kernels::Gemm>(k, &dec.gemvs.abi.bgl, &bind, &params, grid);
  }

  /// `Pass::gemm` for a [`StackedLinear`], copying parts through `out.scratch` only when mixed
  /// types split the projection.
  pub(crate) fn gemm_stacked(
    &mut self,
    a: &Buffer,
    l: &StackedLinear,
    out: StackedOut<'_>,
    epilogue: Epilogue,
  ) {
    match l {
      StackedLinear::Single(linear) => self.gemm(a, linear, out.dst, out.rows, epilogue),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemm(a, &part.linear, out.scratch, out.rows, epilogue);
          self.copy_cols(
            out.scratch,
            out.dst,
            CopyColsArgs {
              src_stride: part.linear.width(),
              dst_stride: out.stride,
              dst_off: part.col_off,
              cols: part.cols,
              rows: out.rows,
            },
          );
        }
      }
    }
  }

  /// `Pass::gemv_rms` for a [`StackedLinear`] (writes straight to `dst[col_off..]`, zero scratch).
  pub(crate) fn gemv_rms_stacked(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &StackedLinear,
    dst: &Buffer,
    eps: f32,
  ) {
    let args = GemvRmsArgs { eps, swiglu: false };
    match l {
      StackedLinear::Single(linear) => self.gemv_rms(x, n, linear, dst, 0, args),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemv_rms(x, n, &part.linear, dst, part.col_off, args);
        }
      }
    }
  }

  /// `Pass::gemv_batch` for a [`StackedLinear`], copying parts through `out.scratch` only when
  /// split.
  #[cfg(test)]
  pub(crate) fn gemv_batch_stacked(
    &mut self,
    a: &Buffer,
    l: &StackedLinear,
    out: StackedOut<'_>,
    epilogue: Epilogue,
  ) {
    match l {
      StackedLinear::Single(linear) => self.gemv_batch(a, linear, out.dst, out.rows, epilogue),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemv_batch(a, &part.linear, out.scratch, out.rows, epilogue);
          self.copy_cols(
            out.scratch,
            out.dst,
            CopyColsArgs {
              src_stride: part.linear.width(),
              dst_stride: out.stride,
              dst_off: part.col_off,
              cols: part.cols,
              rows: out.rows,
            },
          );
        }
      }
    }
  }

  /// `Pass::gemv_batch_rms` for a [`StackedLinear`], copying parts through `out.scratch` only when
  /// split.
  pub(crate) fn gemv_batch_rms_stacked(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &StackedLinear,
    out: StackedOut<'_>,
    eps: f32,
  ) {
    let args = GemvRmsArgs { eps, swiglu: false };
    match l {
      StackedLinear::Single(linear) => self.gemv_batch_rms(x, n, linear, out.dst, out.rows, args),
      StackedLinear::Split { parts, .. } => {
        for part in parts {
          self.gemv_batch_rms(x, n, &part.linear, out.scratch, out.rows, args);
          self.copy_cols(
            out.scratch,
            out.dst,
            CopyColsArgs {
              src_stride: part.linear.width(),
              dst_stride: out.stride,
              dst_off: part.col_off,
              cols: part.cols,
              rows: out.rows,
            },
          );
        }
      }
    }
  }

  /// Dispatches one of the 8-row `gemv_b8*` kernels across `m` rows in chunks of up to 8,
  /// selecting the tightest `M_MAX` specialization (`2`, `4`, or `8`) for each chunk and splitting
  /// wide grids across `wg.y` above 65,535 workgroups.
  fn dispatch_gemv_batch<P, S>(
    &mut self,
    bind: &kernels::GemmBind<'_>,
    l: &Linear,
    args: GemvBatchArgs,
    select: impl FnOnce(&kernels::GemvKernels) -> &SgPair<P, S>,
  ) where
    P: Kernel<Abi = kernels::Gemm, Axis = (GemmWeight, kernels::BatchCap)>,
    S: Kernel<Abi = kernels::Gemm, Axis = (GemmWeight, kernels::BatchCap)>,
  {
    let dec = self.gpu.decoder();
    let pair = select(&dec.gemvs);
    let gx = args.wgs.min(65535) as u32;
    let gy = args.wgs.div_ceil(65535) as u32;
    for r0 in (0..args.m).step_by(8) {
      let take = 8.min(args.m - r0);
      let k = dec.gemvs.get_pair(
        &self.gpu.device,
        pair,
        (l.weight.kind(), kernels::BatchCap::for_rows(take)),
        |r| self.gpu.record_lazy_rejected(r),
      );
      let params = kernels::GemmParams {
        m: take as u32,
        n: args.out_n as u32,
        k: l.k as u32,
        mode: args.mode,
        alpha: args.alpha,
        dual: l.dual as u32,
        offset: r0 as u32,
        src_k: l.src_k as u32,
      };
      self.dispatch_typed_shared::<kernels::Gemm>(
        k,
        &dec.gemvs.abi.bgl,
        bind,
        &params,
        [gx, gy, 1],
      );
    }
  }

  /// `c[r][..]` = `epilogue(a[r]·Wᵀ + b)` for `m` rows, reading each weight row once per up to 8
  /// rows without the GEMM's 64-row tile padding or f16 activation rounding.
  pub(crate) fn gemv_batch(
    &mut self,
    a: &Buffer,
    l: &Linear,
    c: &Buffer,
    m: usize,
    epilogue: Epilogue,
  ) {
    assert_eq!(l.dual, 0, "gemv_batch does not yet write dual-bias outputs");
    assert_eq!(l.src_k, 0, "gemv_batch does not support padded src_k");
    let [mode, alpha_bits] = epilogue.params();
    let bind = kernels::GemmBind {
      a4: a,
      norm_w4: &l.bias,
      c,
      w2: l.weight.buffer(),
      scales: l.weight.scales().unwrap_or(&l.bias),
    };
    let args = GemvBatchArgs {
      m,
      out_n: l.cols,
      wgs: l.cols.div_ceil(8),
      mode,
      alpha: f32::from_bits(alpha_bits),
    };
    self.dispatch_gemv_batch(&bind, l, args, |g| &g.b8);
  }

  /// Single-pass fused `RMSNorm(x, n, args.eps) · Wᵀ` for `m` rows and a biasless `Linear`. With
  /// `args.swiglu`, `l` is row-interleaved `[up_0, gate_0, ...]` and writes `SiLU(gate) · up`.
  pub(crate) fn gemv_batch_rms(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &Linear,
    c: &Buffer,
    m: usize,
    args: GemvRmsArgs,
  ) {
    let GemvRmsArgs { eps, swiglu } = args;
    assert_eq!(l.dual, 0, "gemv_batch_rms does not support dual-bias outputs");
    assert_eq!(l.src_k, 0, "gemv_batch_rms does not support padded src_k");
    let bind = kernels::GemmBind {
      a4: x,
      norm_w4: &n.w,
      c,
      w2: l.weight.buffer(),
      scales: l.weight.scales().unwrap_or(&l.bias),
    };
    let (out_n, wgs) = if swiglu {
      assert!(l.cols.is_multiple_of(2), "gemv_batch_rms swiglu expects interleaved up/gate rows");
      let pairs = l.cols / 2;
      (pairs, pairs.div_ceil(4))
    } else {
      (l.cols, l.cols.div_ceil(8))
    };
    let args = GemvBatchArgs { m, out_n, wgs, mode: 0, alpha: eps };
    if swiglu {
      self.dispatch_gemv_batch(&bind, l, args, |g| &g.b8_rms_swiglu);
    } else {
      self.dispatch_gemv_batch(&bind, l, args, |g| &g.b8_rms);
    }
  }

  /// Fused `RMSNorm(x, n, args.eps) · Wᵀ` into `c[offset..]` for one row `x` and a biasless
  /// `Linear` (two rows per 64-thread workgroup). With `args.swiglu`, `l` is row-interleaved
  /// `[up_0, gate_0, ...]` and `c[offset + i] = SiLU(gate_i) · up_i`.
  pub fn gemv_rms(
    &mut self,
    x: &Buffer,
    n: &Channels,
    l: &Linear,
    c: &Buffer,
    offset: usize,
    args: GemvRmsArgs,
  ) {
    let GemvRmsArgs { eps, swiglu } = args;
    let params = kernels::GemmParams {
      m: 1,
      n: l.cols as u32,
      k: l.k as u32,
      mode: swiglu as u32,
      alpha: eps,
      dual: 0,
      offset: offset as u32,
      src_k: l.src_k as u32,
    };
    let bind = kernels::GemmBind {
      a4: x,
      norm_w4: &n.w,
      c,
      w2: l.weight.buffer(),
      scales: l.weight.scales().unwrap_or(&l.bias),
    };
    let dec = self.gpu.decoder();
    let on_reject = |r| self.gpu.record_lazy_rejected(r);
    let (k, grid) = if swiglu {
      (
        dec.gemvs.get_pair(
          &self.gpu.device,
          &dec.gemvs.wide_rms_swiglu,
          l.weight.kind(),
          on_reject,
        ),
        [l.cols as u32 / 2, 1, 1],
      )
    } else {
      (
        dec.gemvs.get_pair(&self.gpu.device, &dec.gemvs.wide_rms, l.weight.kind(), on_reject),
        [l.cols as u32, 1, 1],
      )
    };
    self.dispatch_typed_shared::<kernels::Gemm>(k, &dec.gemvs.abi.bgl, &bind, &params, grid);
  }
}
