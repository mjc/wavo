// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

use super::super::{Buffer, Gpu, Linear, LinearWeight, Pipeline, module, pipeline, shader};
use super::Pass;

/// `tiger.wgsl` portable FXC-safe kernels for DBS-TIGER-DnR separator.
pub(in crate::gpu) struct Tiger {
  pub(super) glob_ln: Pipeline,
  pub(super) glob_ln_to_h: Pipeline,
  pub(super) dw_conv_norm: Pipeline,
  pub(super) dw_conv_norm_h: Pipeline,
  pub(super) dw_conv_norm_pair: Pipeline,
  pub(super) dw_conv_norm_pair_h: Pipeline,
  pub(super) dw_conv_norm_ims_h: Pipeline,
  pub(super) dw_conv_norm_ims_h_f32: Pipeline,
  pub(super) avg_pool5_h: Pipeline,
  pub(super) avg_pool_add_h: Pipeline,
  pub(super) concat_transpose: Pipeline,
  pub(super) add_pack_res: Pipeline,
  pub(super) qkv_post: Pipeline,
  pub(super) qkv_post_tiled: Pipeline,
  pub(super) softmax_rows: Pipeline,
  pub(super) scatter_ctx: Pipeline,
  pub(super) out_proj_post: Pipeline,
  pub(super) ln_add_res_transpose: Pipeline,
  pub(super) ln_add_res_inplace: Pipeline,
  pub(super) ln_add_res_pack: Pipeline,
}

impl Tiger {
  pub(super) fn compile(gpu: &Gpu) -> Self {
    let m = module(&gpu.device, &shader::tiger_source());
    let k = |entry: &str| pipeline(&gpu.device, &m, entry, &[]);
    Self {
      glob_ln: k("glob_ln"),
      glob_ln_to_h: k("glob_ln_to_h"),
      dw_conv_norm: k("dw_conv_norm"),
      dw_conv_norm_h: k("dw_conv_norm_h"),
      dw_conv_norm_pair: k("dw_conv_norm_pair"),
      dw_conv_norm_pair_h: k("dw_conv_norm_pair_h"),
      dw_conv_norm_ims_h: k("dw_conv_norm_ims_h"),
      dw_conv_norm_ims_h_f32: k("dw_conv_norm_ims_h_f32"),
      avg_pool5_h: k("avg_pool5_h"),
      avg_pool_add_h: k("avg_pool_add_h"),
      concat_transpose: k("concat_transpose"),
      add_pack_res: k("add_pack_res"),
      qkv_post: k("qkv_post"),
      qkv_post_tiled: k("qkv_post_tiled"),
      softmax_rows: k("softmax_rows"),
      scatter_ctx: k("scatter_ctx"),
      out_proj_post: k("out_proj_post"),
      ln_add_res_transpose: k("ln_add_res_transpose"),
      ln_add_res_inplace: k("ln_add_res_inplace"),
      ln_add_res_pack: k("ln_add_res_pack"),
    }
  }

  fn get(gpu: &Gpu) -> &Self {
    gpu.kernels.tiger.get_or_init(|| Self::compile(gpu))
  }
}

/// Constructs a temporary [`Linear`] view over an activation buffer `[n_pad, k]` (already padded
/// to `k % 32 == 0` and `n_pad % 64 == 0`) with zeroed `bias` for `Pass::gemm`.
pub(crate) fn tiger_linear_view(weight: &Buffer, bias: &Buffer, cols: usize, k: usize) -> Linear {
  assert!(k.is_multiple_of(32), "tiger_linear_view k={k} must be a multiple of 32");
  let n = cols.next_multiple_of(64);
  let out_cols = if cols.is_multiple_of(32) { cols } else { n };
  Linear {
    n,
    cols: out_cols,
    k,
    src_k: 0,
    dual: 0,
    fits_f16: true,
    weight: LinearWeight::F32(weight.clone()),
    bias: bias.clone(),
  }
}

fn grid_2d(groups: usize) -> [usize; 3] {
  [groups.clamp(1, 65535), groups.div_ceil(65535).max(1), 1]
}

/// Parameters for [`Pass::tiger_glob_ln`].
#[derive(Clone, Copy)]
pub(crate) struct TigerGlobLnArgs {
  pub other: usize,
  pub len: usize,
  pub c: usize,
  pub eps: f32,
  pub prelu: Option<f32>,
}

/// Parameters for [`Pass::tiger_dw_conv_norm`].
#[derive(Clone, Copy)]
pub(crate) struct TigerDwConvArgs {
  pub other: usize,
  pub in_len: usize,
  pub c: usize,
  pub kernel: usize,
  pub stride: usize,
  pub sigmoid: bool,
  pub relu: bool,
}

/// Parameters for [`Pass::tiger_dw_conv_norm_pair`].
#[derive(Clone, Copy)]
pub(crate) struct TigerConvDims {
  pub other: usize,
  pub in_len: usize,
  pub c: usize,
  pub kernel: usize,
}

/// Parameters for [`Pass::tiger_dw_conv_norm_ims_h`].
#[derive(Clone, Copy)]
pub(crate) struct TigerImsArgs {
  pub other: usize,
  pub local_len: usize,
  pub global_len: usize,
  pub c: usize,
  pub kernel: usize,
}

/// Parameters for [`Pass::tiger_avg_pool_add_h`].
#[derive(Clone, Copy)]
pub(crate) struct TigerAvgPoolArgs {
  pub other: usize,
  pub c: usize,
  pub src_len: usize,
  pub dst_len: usize,
  pub overwrite: bool,
}

/// Transpose shape shared by [`Pass::tiger_concat_transpose`] and
/// [`Pass::tiger_ln_add_res_transpose`].
#[derive(Clone, Copy)]
pub(crate) struct TigerTransposeDims {
  pub d0: usize,
  pub d1: usize,
  pub d: usize,
  pub d_k: usize,
}

/// Pack dimensions shared by [`Pass::tiger_add_pack_res`] and [`Pass::tiger_out_proj_post`].
#[derive(Clone, Copy)]
pub(crate) struct TigerPackDims {
  pub rows: usize,
  pub d: usize,
  pub d_n: usize,
  pub d_k: usize,
}

/// Dimensions shared by [`Pass::tiger_ln_add_res_inplace`] and [`Pass::tiger_ln_add_res_pack`].
#[derive(Clone, Copy)]
pub(crate) struct TigerLnResDims {
  pub rows: usize,
  pub d: usize,
  pub d_k: usize,
}

/// Parameters for [`Pass::tiger_qkv_post`].
#[derive(Clone, Copy)]
pub(crate) struct TigerQkvPostArgs {
  pub seq_len: usize,
  pub other_len: usize,
  pub hc: usize,
  pub vh: usize,
  pub qkv_all_n: usize,
  pub qk_dim_p: usize,
  pub seq_len_k: usize,
  pub head_idx: usize,
}

/// Parameters for [`Pass::tiger_scatter_ctx`].
#[derive(Clone, Copy)]
pub(crate) struct TigerScatterCtxArgs {
  pub seq_len: usize,
  pub other_len: usize,
  pub vh: usize,
  pub v_dim_n: usize,
  pub d: usize,
  pub d_k: usize,
  pub head_idx: usize,
  pub is_last: bool,
}

fn glob_ln_params(args: TigerGlobLnArgs) -> [u32; 8] {
  let (do_prelu, alpha) = match args.prelu {
    Some(a) => (1u32, a.to_bits()),
    None => (0u32, 0u32),
  };
  [args.len as u32, args.c as u32, args.eps.to_bits(), do_prelu, alpha, args.other as u32, 0, 0]
}

fn dw_conv_params(args: TigerDwConvArgs, has_bias: bool, has_norm: bool) -> [u32; 8] {
  let flags = (args.stride as u32)
    | ((args.kernel as u32) << 4)
    | ((has_bias as u32) << 8)
    | ((args.sigmoid as u32) << 9)
    | ((args.relu as u32) << 10)
    | ((!has_norm as u32) << 11);
  [args.in_len as u32, args.c as u32, flags, args.other as u32, 1e-8f32.to_bits(), 0, 0, 0]
}

fn pair_conv_params(args: TigerConvDims) -> [u32; 8] {
  [
    args.in_len as u32,
    args.c as u32,
    args.kernel as u32,
    args.other as u32,
    1e-8f32.to_bits(),
    0,
    0,
    0,
  ]
}

impl Pass<'_> {
  /// Per-sequence `GlobLN(1, c, eps)` in place over `x` `[other, len, c]`, with optional `PReLU`.
  pub(crate) fn tiger_glob_ln(
    &mut self,
    x: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    args: TigerGlobLnArgs,
  ) {
    self.run(
      &Tiger::get(self.gpu).glob_ln,
      &[x, nw, nb],
      &glob_ln_params(args),
      grid_2d(args.other),
    );
  }

  /// Per-sequence `GlobLN(1, c, eps)` + optional `PReLU` reading F32 `x` and writing packed
  /// F16x2 `u32` pairs to `out_h`.
  pub(crate) fn tiger_glob_ln_to_h(
    &mut self,
    x: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    out_h: &Buffer,
    args: TigerGlobLnArgs,
  ) {
    self.run(
      &Tiger::get(self.gpu).glob_ln_to_h,
      &[x, nw, nb, out_h],
      &glob_ln_params(args),
      grid_2d(args.other),
    );
  }

  /// Depthwise `Conv1d` (`k=1|5`, `stride=1|2`, `pad=k/2`) + optional `ReLU` over F32
  /// `[other, in_len, c]` (`skip_norm` path used by `globalatt.dw`).
  pub(crate) fn tiger_dw_conv_norm(
    &mut self,
    x: &Buffer,
    dw_w: &Buffer,
    dw_b: Option<&Buffer>,
    norm: Option<(&Buffer, &Buffer)>,
    out: &Buffer,
    args: TigerDwConvArgs,
  ) {
    let b_buf = dw_b.unwrap_or(&self.gpu.spare);
    let (nw, nb) = norm.unwrap_or((&self.gpu.spare, &self.gpu.spare));
    let params = dw_conv_params(args, dw_b.is_some(), norm.is_some());
    self.run(
      &Tiger::get(self.gpu).dw_conv_norm,
      &[x, dw_w, b_buf, nw, nb, out],
      &params,
      grid_2d(args.other),
    );
  }

  /// Depthwise `Conv1d` + `GlobLN` over packed F16x2 `u32` input and output buffers.
  pub(crate) fn tiger_dw_conv_norm_h(
    &mut self,
    x_h: &Buffer,
    dw_w: &Buffer,
    dw_b: Option<&Buffer>,
    (nw, nb): (&Buffer, &Buffer),
    out_h: &Buffer,
    args: TigerDwConvArgs,
  ) {
    let b_buf = dw_b.unwrap_or(&self.gpu.spare);
    let params = dw_conv_params(args, dw_b.is_some(), true);
    self.run(
      &Tiger::get(self.gpu).dw_conv_norm_h,
      &[x_h, dw_w, b_buf, nw, nb, out_h],
      &params,
      grid_2d(args.other),
    );
  }

  /// Fused IMS `gate` + `val` depthwise conv reading F32 `x` and packing `(gate, val)` as F16x2
  /// `u32` pairs into `out_gv`.
  pub(crate) fn tiger_dw_conv_norm_pair(
    &mut self,
    x: &Buffer,
    params_buf: &Buffer,
    out_gv: &Buffer,
    args: TigerConvDims,
  ) {
    self.run(
      &Tiger::get(self.gpu).dw_conv_norm_pair,
      &[x, params_buf, out_gv],
      &pair_conv_params(args),
      grid_2d(args.other),
    );
  }

  /// Fused IMS `gate` + `val` depthwise conv reading packed F16x2 `x_h` and packing `(gate, val)`
  /// as F16x2 `u32` pairs into `out_gv`.
  pub(crate) fn tiger_dw_conv_norm_pair_h(
    &mut self,
    x_h: &Buffer,
    params_buf: &Buffer,
    out_gv: &Buffer,
    args: TigerConvDims,
  ) {
    self.run(
      &Tiger::get(self.gpu).dw_conv_norm_pair_h,
      &[x_h, params_buf, out_gv],
      &pair_conv_params(args),
      grid_2d(args.other),
    );
  }

  /// Fused `InjectionMultiSum` reading packed F16x2 `local_h` and `g_gv`, writing packed F16x2
  /// `out_h` (or F32 `out_h` when `out_f32` is true for the final `last[0]` level before
  /// `proj_out`).
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn tiger_dw_conv_norm_ims_h(
    &mut self,
    local_h: &Buffer,
    dw_w: &Buffer,
    (nw, nb): (&Buffer, &Buffer),
    g_gv: &Buffer,
    out: &Buffer,
    args: TigerImsArgs,
    out_f32: bool,
  ) {
    let params = [
      args.local_len as u32,
      args.global_len as u32,
      args.c as u32,
      args.kernel as u32,
      args.other as u32,
      1e-8f32.to_bits(),
      0,
      0,
    ];
    let t = Tiger::get(self.gpu);
    let pipe = if out_f32 { &t.dw_conv_norm_ims_h_f32 } else { &t.dw_conv_norm_ims_h };
    self.run(pipe, &[local_h, dw_w, nw, nb, g_gv, out], &params, grid_2d(args.other));
  }

  /// Sums 5 packed F16x2 `adaptive_avg_pool1d` pyramid levels into F32 `out` `[other, dst_len, c]`.
  pub(crate) fn tiger_avg_pool5_h(
    &mut self,
    levels: [&Buffer; 5],
    lens: [usize; 5],
    out: &Buffer,
    other: usize,
    c: usize,
    dst_len: usize,
  ) {
    let params = [
      other as u32,
      c as u32,
      dst_len as u32,
      lens[0] as u32,
      lens[1] as u32,
      lens[2] as u32,
      lens[3] as u32,
      lens[4] as u32,
    ];
    self.run(
      &Tiger::get(self.gpu).avg_pool5_h,
      &[levels[0], levels[1], levels[2], levels[3], levels[4], out],
      &params,
      [(c / 2).div_ceil(128), dst_len, other],
    );
  }

  /// Accumulates one packed F16x2 `adaptive_avg_pool1d` level into F32 `out`.
  pub(crate) fn tiger_avg_pool_add_h(
    &mut self,
    src_h: &Buffer,
    out: &Buffer,
    args: TigerAvgPoolArgs,
  ) {
    let params = [
      args.other as u32,
      args.c as u32,
      args.dst_len as u32,
      args.src_len as u32,
      args.overwrite as u32,
      0,
      0,
      0,
    ];
    self.run(
      &Tiger::get(self.gpu).avg_pool_add_h,
      &[src_h, out],
      &params,
      [(args.c / 2).div_ceil(128), args.dst_len, args.other],
    );
  }

  /// Optional `concat_block` fused with `[d0, d1, d_k] -> [d1, d0, d_k]` transpose.
  pub(crate) fn tiger_concat_transpose(
    &mut self,
    mixture: &Buffer,
    x: &Buffer,
    concat: Option<(&Buffer, &Buffer, f32)>,
    dst: &Buffer,
    dims: TigerTransposeDims,
  ) {
    let (w, b, do_concat, prelu_bits) = match concat {
      Some((w, b, p)) => (w, b, 1u32, p.to_bits()),
      None => (&self.gpu.spare, &self.gpu.spare, 0u32, 0u32),
    };
    let params = [
      dims.d0 as u32,
      dims.d1 as u32,
      dims.d as u32,
      dims.d_k as u32,
      prelu_bits,
      do_concat,
      dims.d as u32,
      0,
    ];
    self.run(
      &Tiger::get(self.gpu).concat_transpose,
      &[mixture, x, w, b, dst],
      &params,
      [dims.d1.div_ceil(4), dims.d0, 1],
    );
  }

  /// Residual add and stride pack from `src` (`d_n`) + `res` (`d_k`) -> `dst` (`d_k`).
  pub(crate) fn tiger_add_pack_res(
    &mut self,
    src: &Buffer,
    res: &Buffer,
    dst: &Buffer,
    dims: TigerPackDims,
  ) {
    let params = [dims.rows as u32, dims.d as u32, dims.d_n as u32, dims.d_k as u32, 0, 0, 0, 0];
    self.run(
      &Tiger::get(self.gpu).add_pack_res,
      &[src, res, dst],
      &params,
      grid_2d(dims.rows.div_ceil(4)),
    );
  }

  /// Fused Q/K/V `PReLU` + `LayerNorm4D(eps=1e-5)` straight into padded `q_pack`, `k_pack`, `v_t`.
  pub(crate) fn tiger_qkv_post(
    &mut self,
    qkv_all: &Buffer,
    head_params: &Buffer,
    q_pack: &Buffer,
    k_pack: &Buffer,
    v_t: &Buffer,
    args: TigerQkvPostArgs,
  ) {
    let params = [
      args.seq_len as u32,
      args.other_len as u32,
      args.hc as u32,
      args.vh as u32,
      args.qkv_all_n as u32,
      args.qk_dim_p as u32,
      args.seq_len_k as u32,
      args.head_idx as u32,
    ];
    let t = Tiger::get(self.gpu);
    if 2 * args.hc + args.vh <= 48 && args.hc <= 16 && args.vh <= 48 {
      self.run(
        &t.qkv_post_tiled,
        &[qkv_all, head_params, q_pack, k_pack, v_t],
        &params,
        [args.seq_len.div_ceil(32), args.other_len, 1],
      );
    } else {
      let total = args.other_len * args.seq_len;
      self.run(
        &t.qkv_post,
        &[qkv_all, head_params, q_pack, k_pack, v_t],
        &params,
        grid_2d(total.div_ceil(64)),
      );
    }
  }

  /// Row softmax over `scores [seq_len, scores_ld]`, zeroing `[seq_len..seq_len_k)`.
  pub(crate) fn tiger_softmax_rows(
    &mut self,
    scores: &Buffer,
    seq_len: usize,
    scores_ld: usize,
    seq_len_k: usize,
    scale: f32,
  ) {
    let params = [seq_len as u32, scores_ld as u32, seq_len_k as u32, scale.to_bits(), 0, 0, 0, 0];
    self.run(&Tiger::get(self.gpu).softmax_rows, &[scores], &params, [seq_len, 1, 1]);
  }

  /// Scatters head context `ctx [seq_len, v_dim_n]` into `concat [other_len, seq_len, d_k]`.
  pub(crate) fn tiger_scatter_ctx(
    &mut self,
    ctx: &Buffer,
    concat: &Buffer,
    args: TigerScatterCtxArgs,
  ) {
    let h_flag = ((args.head_idx * args.vh) as u32) | ((args.is_last as u32) << 16);
    let params = [
      args.seq_len as u32,
      args.other_len as u32,
      args.vh as u32,
      args.v_dim_n as u32,
      args.d_k as u32,
      h_flag,
      args.d as u32,
      0,
    ];
    self.run(
      &Tiger::get(self.gpu).scatter_ctx,
      &[ctx, concat],
      &params,
      [args.seq_len.div_ceil(4), args.other_len, 1],
    );
  }

  /// Fused `out_proj` `PReLU` + `LayerNorm4D(eps=1e-5)` + residual add into `dst`.
  pub(crate) fn tiger_out_proj_post(
    &mut self,
    src: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    dst: &Buffer,
    dims: TigerPackDims,
    prelu: f32,
  ) {
    let params =
      [dims.rows as u32, dims.d as u32, dims.d_n as u32, dims.d_k as u32, prelu.to_bits(), 0, 0, 0];
    self.run(&Tiger::get(self.gpu).out_proj_post, &[src, nw, nb, dst], &params, grid_2d(dims.rows));
  }

  /// `LayerNorm4D(src, eps=1e-5) + res` written transposed `[d0, d1, d_k] -> [d1, d0, d_k]`.
  pub(crate) fn tiger_ln_add_res_transpose(
    &mut self,
    src: &Buffer,
    res: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    dst: &Buffer,
    dims: TigerTransposeDims,
  ) {
    let params = [dims.d0 as u32, dims.d1 as u32, dims.d as u32, dims.d_k as u32, 0, 0, 0, 0];
    self.run(
      &Tiger::get(self.gpu).ln_add_res_transpose,
      &[src, res, nw, nb, dst],
      &params,
      [dims.d1, dims.d0, 1],
    );
  }

  /// In-place `dst += LayerNorm4D(src, eps=1e-5)` (intermediate separator iterations).
  pub(crate) fn tiger_ln_add_res_inplace(
    &mut self,
    src: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    dst: &Buffer,
    dims: TigerLnResDims,
  ) {
    let params = [dims.rows as u32, dims.d as u32, dims.d_k as u32, 0, 0, 0, 0, 0];
    self.run(
      &Tiger::get(self.gpu).ln_add_res_inplace,
      &[src, nw, nb, dst],
      &params,
      grid_2d(dims.rows),
    );
  }

  /// Final-iteration `dst = res + LayerNorm4D(src, eps=1e-5)` written unpadded `[rows, d]`.
  pub(crate) fn tiger_ln_add_res_pack(
    &mut self,
    src: &Buffer,
    res: &Buffer,
    nw: &Buffer,
    nb: &Buffer,
    dst: &Buffer,
    dims: TigerLnResDims,
  ) {
    let params = [dims.rows as u32, dims.d as u32, dims.d_k as u32, 0, 0, 0, 0, 0];
    self.run(
      &Tiger::get(self.gpu).ln_add_res_pack,
      &[src, res, nw, nb, dst],
      &params,
      grid_2d(dims.rows),
    );
  }
}
