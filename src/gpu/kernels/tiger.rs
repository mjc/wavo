// Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo
//! DBS-TIGER-DnR portable FXC-safe kernel interfaces, packed flags, and lazy pipeline slots.

use super::REDUCE_WG;
use super::gemm::{GEMM_RED256, GEMM_SUM64};
use crate::gpu::kernel::{Abi, Caps, Frag, OpSlot, interface, kernels, packed};

/// Shared Tiger scalar/vec2 helpers (Chan merge, safe sigmoid, PReLU, F16x2 pack).
pub(super) static TIGER_COMMON: Frag =
  Frag { src: include_str!("tiger_common.wgsl"), uses: &[&super::ACTIVATIONS] };
/// Shared workgroup Chan/Welford moment reductions parameterized by `WG`.
pub(super) static TIGER_MOMENTS: Frag =
  Frag { src: include_str!("tiger_moments.wgsl"), uses: &[&TIGER_COMMON] };
/// Paired equal-length Chan/Welford moment reduction parameterized by `WG`.
pub(super) static TIGER_MOMENTS_PAIR: Frag =
  Frag { src: include_str!("tiger_moments_pair.wgsl"), uses: &[&TIGER_MOMENTS] };
/// Shared adaptive average pool 1D source range helper.
pub(super) static TIGER_AVG_POOL: Frag =
  Frag { src: include_str!("tiger_avg_pool.wgsl"), uses: &[] };
/// Shared Q/K/V padding zeroer for `qkv_post` and `qkv_post_tiled`.
pub(super) static TIGER_QKV_COMMON: Frag =
  Frag { src: include_str!("tiger_qkv_common.wgsl"), uses: &[] };
/// Shared 64-thread LayerNorm4D(eps=1e-5) moments helper for Tiger residual kernels.
pub(super) static TIGER_LN_STATS: Frag = Frag {
  src: include_str!("tiger_ln_stats.wgsl"),
  uses: &[&TIGER_COMMON, &GEMM_RED256, &GEMM_SUM64],
};
/// Shared packed F16x2 depthwise Conv1d stats and apply passes.
pub(super) static TIGER_DW_H_CONV: Frag =
  Frag { src: include_str!("tiger_dw_h_conv.wgsl"), uses: &[&TIGER_COMMON] };
/// Packed F16x2 store helper for `dw_conv_norm_ims_h`.
pub(super) static TIGER_IMS_STORE_H: Frag = Frag {
  src: "fn ims_store(idx: u32, v: vec2<f32>) { imh_out[idx] = pack_f16x2(v); }",
  uses: &[&TIGER_COMMON],
};
/// F32 store helper for `dw_conv_norm_ims_h_f32`.
pub(super) static TIGER_IMS_STORE_F32: Frag =
  Frag { src: "fn ims_store(idx: u32, v: vec2<f32>) { imh_out[idx] = v; }", uses: &[] };
/// F32 I/O and store helpers for `tiger_dw_conv_norm_pair.wgsl`.
pub(super) static TIGER_PAIR_IO_F32: Frag =
  Frag { src: include_str!("tiger_dw_pair_io_f32.wgsl"), uses: &[&TIGER_COMMON] };
/// Packed F16x2 I/O and store helpers for `tiger_dw_conv_norm_pair.wgsl`.
pub(super) static TIGER_PAIR_IO_H: Frag =
  Frag { src: include_str!("tiger_dw_pair_io_h.wgsl"), uses: &[&TIGER_COMMON] };

packed!(
  /// Packed `dw_conv_norm` / `dw_conv_norm_h` flags (`stride: 0..4`, `kernel: 4..8`,
  /// `has_bias: 8..9`, `do_sig: 9..10`, `do_relu: 10..11`, `skip_norm: 11..12`).
  pub(in crate::gpu) TigerDwConvFlags("tdw") = TIGER_DW_CONV_FLAGS {
    stride: 0..4,
    kernel: 4..8,
    has_bias: 8..9,
    do_sig: 9..10,
    do_relu: 10..11,
    skip_norm: 11..12,
  }
);

packed!(
  /// Packed `scatter_ctx` head offset and last-head flag (`h_off: 0..16`, `is_last: 16..17`).
  pub(in crate::gpu) TigerScatterFlag("tsc") = TIGER_SCATTER_FLAG {
    h_off: 0..16,
    is_last: 16..17,
  }
);

pub(super) const fn tiger_grid_2d(groups: u32) -> [u32; 3] {
  let x = if groups == 0 {
    1
  } else if groups > 65535 {
    65535
  } else {
    groups
  };
  let y = groups.div_ceil(65535);
  let y = if y == 0 { 1 } else { y };
  [x, y, 1]
}

interface! {
  /// Per-sequence `GlobLN(1, c, eps)` + optional `PReLU` in place over F32 `[other, len, c]`.
  pub(in crate::gpu) TigerGlobLn,
  TigerGlobLnParams {
    len: u32,
    c: u32,
    eps: f32,
    do_prelu: u32,
    prelu_alpha: f32,
    other_len: u32,
  },
  TigerGlobLnBind {
    gln_x: read_write f32,
    gln_w: read f32,
    gln_b: read f32,
  },
}

interface! {
  /// Per-sequence `GlobLN` + optional `PReLU` reading F32 and writing packed F16x2 `u32` pairs.
  pub(in crate::gpu) TigerGlobLnToH,
  params: TigerGlobLn,
  TigerGlobLnToHBind {
    gh_x: read vec2<f32>,
    gh_w: read vec2<f32>,
    gh_b: read vec2<f32>,
    gh_out: read_write u32,
  },
}

interface! {
  /// Adaptive average pool 1D summing 5 packed F16x2 pyramid levels into F32 output.
  pub(in crate::gpu) TigerAvgPool5H,
  TigerAvgPool5HParams {
    other_len: u32,
    c: u32,
    dst_len: u32,
    len0: u32,
    len1: u32,
    len2: u32,
    len3: u32,
    len4: u32,
  },
  TigerAvgPool5HBind {
    aph_s0: read u32,
    aph_s1: read u32,
    aph_s2: read u32,
    aph_s3: read u32,
    aph_s4: read u32,
    aph_out: read_write vec2<f32>,
  },
}

interface! {
  /// Generic adaptive average pool 1D add for depth != 5 (packed F16x2 source -> F32 dst).
  pub(in crate::gpu) TigerAvgPoolAddH,
  TigerAvgPoolAddHParams {
    other_len: u32,
    c: u32,
    dst_len: u32,
    src_len: u32,
    overwrite: u32,
  },
  TigerAvgPoolAddHBind {
    apa_src: read u32,
    apa_out: read_write vec2<f32>,
  },
}

interface! {
  /// Optional `concat_block` fused with `[d0, d1, d_k] -> [d1, d0, d_k]` transpose.
  pub(in crate::gpu) TigerConcatTranspose,
  TigerConcatTransposeParams {
    d0: u32,
    d1: u32,
    d: u32,
    d_k: u32,
    prelu_alpha: f32,
    do_concat: u32,
    mix_stride: u32,
  },
  TigerConcatTransposeBind {
    ct_mix: read f32,
    ct_x: read f32,
    ct_w: read f32,
    ct_b: read f32,
    ct_dst: read_write f32,
  },
}

interface! {
  /// Residual add and stride pack from `ap_src` (`d_n`) + `ap_res` (`d_k`) -> `ap_dst` (`d_k`).
  pub(in crate::gpu) TigerAddPackRes,
  TigerAddPackResParams {
    rows: u32,
    d: u32,
    d_n: u32,
    d_k: u32,
  },
  TigerAddPackResBind {
    ap_src: read f32,
    ap_res: read f32,
    ap_dst: read_write f32,
  },
}

interface! {
  /// Fused Q/K/V `PReLU` + `LayerNorm4D(eps=1e-5)` into padded `Q`, `K`, and transposed `V^T`.
  pub(in crate::gpu) TigerQkvPost,
  TigerQkvPostParams {
    seq_len: u32,
    other_len: u32,
    hc: u32,
    vh: u32,
    qkv_all_n: u32,
    qk_dim_p: u32,
    seq_len_k: u32,
    head_idx: u32,
  },
  TigerQkvPostBind {
    qp_in: read f32,
    qp_hp: read f32,
    qp_q: read_write f32,
    qp_k: read_write f32,
    qp_vt: read_write f32,
  },
}

interface! {
  /// Row softmax over `sm_s [seq_len, scores_ld]`, zeroing `[seq_len..seq_len_k)`.
  pub(in crate::gpu) TigerSoftmaxRows,
  TigerSoftmaxRowsParams {
    seq_len: u32,
    scores_ld: u32,
    seq_len_k: u32,
    scale: f32,
  },
  TigerSoftmaxRowsBind {
    sm_s: read_write f32,
  },
}

interface! {
  /// Scatters head context `sc_ctx [seq_len, v_dim_n]` into `sc_out [other_len, seq_len, d_k]`.
  pub(in crate::gpu) TigerScatterCtx,
  TigerScatterCtxParams {
    seq_len: u32,
    other_len: u32,
    vh: u32,
    v_dim_n: u32,
    d_k: u32,
    head_flag: TigerScatterFlag,
    d: u32,
  },
  TigerScatterCtxBind {
    sc_ctx: read f32,
    sc_out: read_write f32,
  },
}

interface! {
  /// F32 depthwise `Conv1d` + optional `GlobLN` (`skip_norm` path used by `globalatt.dw`).
  pub(in crate::gpu) TigerDwConv,
  TigerDwConvParams {
    in_len: u32,
    c: u32,
    flags: TigerDwConvFlags,
    other_len: u32,
    eps: f32,
  },
  TigerDwConvBind {
    dw_x: read f32,
    dw_w: read f32,
    dw_b: read f32,
    dw_nw: read f32,
    dw_nb: read f32,
    dw_out: read_write f32,
  },
}

interface! {
  /// Packed F16x2 depthwise `Conv1d` + `GlobLN`.
  pub(in crate::gpu) TigerDwConvH,
  params: TigerDwConv,
  TigerDwConvHBind {
    dw_x: read u32,
    dw_w: read vec2<f32>,
    dw_b: read f32,
    dw_nw: read vec2<f32>,
    dw_nb: read vec2<f32>,
    dw_out: read_write u32,
  },
}

interface! {
  /// Fused IMS gate + val depthwise conv reading F32 input and writing packed F16x2 `u32` pairs.
  pub(in crate::gpu) TigerDwPair,
  TigerDwPairParams {
    in_len: u32,
    c: u32,
    kernel: u32,
    other_len: u32,
    eps: f32,
  },
  TigerDwPairBind {
    gp_x: read f32,
    gp_p: read f32,
    gp_gv: read_write u32,
  },
}

interface! {
  /// Fused IMS gate + val depthwise conv reading packed F16x2 input and writing `vec2<u32>`.
  pub(in crate::gpu) TigerDwPairH,
  params: TigerDwPair,
  TigerDwPairHBind {
    gph_x: read u32,
    gph_p: read vec2<f32>,
    gph_gv: read_write vec2<u32>,
  },
}

interface! {
  /// Fused `InjectionMultiSum` reading packed F16x2 and writing packed F16x2 output.
  pub(in crate::gpu) TigerDwImsH,
  TigerDwImsParams {
    loc_len: u32,
    glo_len: u32,
    c: u32,
    kernel: u32,
    other_len: u32,
    eps: f32,
  },
  TigerDwImsHBind {
    dw_x: read u32,
    dw_w: read vec2<f32>,
    imh_nw: read vec2<f32>,
    imh_nb: read vec2<f32>,
    imh_gv: read vec2<u32>,
    imh_out: read_write u32,
  },
}

interface! {
  /// Fused `InjectionMultiSum` reading packed F16x2 and writing F32 `vec2<f32>` output.
  pub(in crate::gpu) TigerDwImsF32,
  params: TigerDwImsH,
  TigerDwImsF32Bind {
    dw_x: read u32,
    dw_w: read vec2<f32>,
    imh_nw: read vec2<f32>,
    imh_nb: read vec2<f32>,
    imh_gv: read vec2<u32>,
    imh_out: read_write vec2<f32>,
  },
}

interface! {
  /// Fused `out_proj` `PReLU` + `LayerNorm4D(eps=1e-5)` + residual add into `ln_dst`.
  pub(in crate::gpu) TigerOutProjPost,
  TigerOutProjPostParams {
    rows: u32,
    d: u32,
    d_n: u32,
    d_k: u32,
    prelu_alpha: f32,
  },
  TigerOutProjPostBind {
    ln_src: read f32,
    ln_nw: read f32,
    ln_nb: read f32,
    ln_dst: read_write f32,
  },
}

interface! {
  /// `LayerNorm4D(ln_src, eps=1e-5) + ln_res` transposed `[d0, d1, d_k] -> [d1, d0, d_k]`.
  pub(in crate::gpu) TigerLnAddResTranspose,
  TigerLnAddResTransposeParams {
    d0: u32,
    d1: u32,
    d: u32,
    d_k: u32,
  },
  TigerLnAddResTransposeBind {
    ln_src: read f32,
    ln_res: read f32,
    ln_nw: read f32,
    ln_nb: read f32,
    ln_dst: read_write f32,
  },
}

interface! {
  /// In-place `ln_dst += LayerNorm4D(ln_src, eps=1e-5)`.
  pub(in crate::gpu) TigerLnAddResInplace,
  TigerLnResParams {
    rows: u32,
    d: u32,
    d_k: u32,
  },
  TigerLnAddResInplaceBind {
    ln_src: read f32,
    ln_nw: read f32,
    ln_nb: read f32,
    ln_dst: read_write f32,
  },
}

interface! {
  /// Final-iteration `ln_dst = ln_res + LayerNorm4D(ln_src, eps=1e-5)` packed `[rows, d]`.
  pub(in crate::gpu) TigerLnAddResPack,
  params: TigerLnAddResInplace,
  TigerLnAddResPackBind {
    ln_src: read f32,
    ln_res: read f32,
    ln_nw: read f32,
    ln_nb: read f32,
    ln_dst: read_write f32,
  },
}

kernels! {
  /// Portable Tiger per-sequence `GlobLN` + optional `PReLU` (`tiger_glob_ln.wgsl`).
  TigerGlobLnKernel = "tiger_glob_ln": TigerGlobLn {
    body: "tiger_glob_ln.wgsl",
    uses: [TIGER_MOMENTS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger F32 -> packed F16x2 `GlobLN` + optional `PReLU` (`tiger_glob_ln_to_h.wgsl`).
  TigerGlobLnToHKernel = "tiger_glob_ln_to_h": TigerGlobLnToH {
    body: "tiger_glob_ln_to_h.wgsl",
    uses: [TIGER_MOMENTS],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger 5-level packed F16x2 adaptive average pool (`tiger_avg_pool5_h.wgsl`).
  TigerAvgPool5HKernel = "tiger_avg_pool5_h": TigerAvgPool5H {
    body: "tiger_avg_pool5_h.wgsl",
    uses: [TIGER_AVG_POOL],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [(p.c / 2).div_ceil(128), p.dst_len, p.other_len],
  }
  /// Portable Tiger single-level packed F16x2 adaptive average pool add (`tiger_avg_pool_add_h.wgsl`).
  TigerAvgPoolAddHKernel = "tiger_avg_pool_add_h": TigerAvgPoolAddH {
    body: "tiger_avg_pool_add_h.wgsl",
    uses: [TIGER_AVG_POOL],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| [(p.c / 2).div_ceil(128), p.dst_len, p.other_len],
  }
  /// Portable Tiger fused `concat_block` + transpose (`tiger_concat_transpose.wgsl`).
  TigerConcatTransposeKernel = "tiger_concat_transpose": TigerConcatTranspose {
    body: "tiger_concat_transpose.wgsl",
    uses: [TIGER_COMMON],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.d1.div_ceil(4), p.d0, 1],
  }
  /// Portable Tiger residual add + stride pack (`tiger_add_pack_res.wgsl`).
  TigerAddPackResKernel = "tiger_add_pack_res": TigerAddPackRes {
    body: "tiger_add_pack_res.wgsl",
    uses: [],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows.div_ceil(4)),
  }
  /// Portable Tiger tiled Q/K/V `PReLU` + `LayerNorm4D` (`tiger_qkv_post_tiled.wgsl`).
  TigerQkvPostTiledKernel = "tiger_qkv_post_tiled": TigerQkvPost {
    body: "tiger_qkv_post_tiled.wgsl",
    uses: [TIGER_COMMON, TIGER_QKV_COMMON],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.seq_len.div_ceil(32), p.other_len, 1],
  }
  /// Portable Tiger generic Q/K/V `PReLU` + `LayerNorm4D` (`tiger_qkv_post.wgsl`).
  TigerQkvPostKernel = "tiger_qkv_post": TigerQkvPost {
    body: "tiger_qkv_post.wgsl",
    uses: [TIGER_COMMON, TIGER_QKV_COMMON],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d((p.other_len * p.seq_len).div_ceil(64)),
  }
  /// Portable Tiger row softmax (`tiger_softmax_rows.wgsl`).
  TigerSoftmaxRowsKernel = "tiger_softmax_rows": TigerSoftmaxRows {
    body: "tiger_softmax_rows.wgsl",
    uses: [REDUCE_WG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.seq_len, 1, 1],
  }
  /// Portable Tiger attention context scatter (`tiger_scatter_ctx.wgsl`).
  TigerScatterCtxKernel = "tiger_scatter_ctx": TigerScatterCtx {
    body: "tiger_scatter_ctx.wgsl",
    uses: [TIGER_SCATTER_FLAG],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| [p.seq_len.div_ceil(4), p.other_len, 1],
  }
  /// Portable Tiger F32 depthwise Conv1d + optional `GlobLN` (`tiger_dw_conv_norm.wgsl`).
  TigerDwConvNormKernel = "tiger_dw_conv_norm": TigerDwConv {
    body: "tiger_dw_conv_norm.wgsl",
    uses: [TIGER_DW_CONV_FLAGS, TIGER_MOMENTS],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger packed F16x2 depthwise Conv1d + `GlobLN` (`tiger_dw_conv_norm_h.wgsl`).
  TigerDwConvNormHKernel = "tiger_dw_conv_norm_h": TigerDwConvH {
    body: "tiger_dw_conv_norm_h.wgsl",
    uses: [TIGER_DW_CONV_FLAGS, TIGER_MOMENTS, TIGER_DW_H_CONV],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger F32 fused IMS gate+val depthwise conv (`tiger_dw_conv_norm_pair.wgsl`).
  TigerDwConvNormPairKernel = "tiger_dw_conv_norm_pair": TigerDwPair {
    body: "tiger_dw_conv_norm_pair.wgsl",
    uses: [TIGER_MOMENTS_PAIR, TIGER_PAIR_IO_F32],
    needs: Caps::PORTABLE,
    wg: 256,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger packed F16x2 fused IMS gate+val depthwise conv (`tiger_dw_conv_norm_pair.wgsl`).
  TigerDwConvNormPairHKernel = "tiger_dw_conv_norm_pair_h": TigerDwPairH {
    body: "tiger_dw_conv_norm_pair.wgsl",
    uses: [TIGER_MOMENTS_PAIR, TIGER_PAIR_IO_H],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger fused `InjectionMultiSum` writing packed F16x2 (`tiger_dw_conv_norm_ims_h.wgsl`).
  TigerDwConvNormImsHKernel = "tiger_dw_conv_norm_ims_h": TigerDwImsH {
    body: "tiger_dw_conv_norm_ims_h.wgsl",
    uses: [TIGER_MOMENTS, TIGER_DW_H_CONV, TIGER_IMS_STORE_H],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger fused `InjectionMultiSum` writing F32 (`tiger_dw_conv_norm_ims_h.wgsl`).
  TigerDwConvNormImsF32Kernel = "tiger_dw_conv_norm_ims_h_f32": TigerDwImsF32 {
    body: "tiger_dw_conv_norm_ims_h.wgsl",
    uses: [TIGER_MOMENTS, TIGER_DW_H_CONV, TIGER_IMS_STORE_F32],
    needs: Caps::PORTABLE,
    wg: 128,
    axis: (),
    grid: |p| tiger_grid_2d(p.other_len),
  }
  /// Portable Tiger `out_proj` `PReLU` + `LayerNorm4D` + residual (`tiger_out_proj_post.wgsl`).
  TigerOutProjPostKernel = "tiger_out_proj_post": TigerOutProjPost {
    body: "tiger_out_proj_post.wgsl",
    uses: [TIGER_LN_STATS],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows),
  }
  /// Portable Tiger `LayerNorm4D` + residual + transpose (`tiger_ln_add_res_transpose.wgsl`).
  TigerLnAddResTransposeKernel = "tiger_ln_add_res_transpose": TigerLnAddResTranspose {
    body: "tiger_ln_add_res_transpose.wgsl",
    uses: [TIGER_LN_STATS],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| [p.d1, p.d0, 1],
  }
  /// Portable Tiger in-place `LayerNorm4D` + residual (`tiger_ln_add_res_inplace.wgsl`).
  TigerLnAddResInplaceKernel = "tiger_ln_add_res_inplace": TigerLnAddResInplace {
    body: "tiger_ln_add_res_inplace.wgsl",
    uses: [TIGER_LN_STATS],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows),
  }
  /// Portable Tiger packed `LayerNorm4D` + residual (`tiger_ln_add_res_pack.wgsl`).
  TigerLnAddResPackKernel = "tiger_ln_add_res_pack": TigerLnAddResPack {
    body: "tiger_ln_add_res_pack.wgsl",
    uses: [TIGER_LN_STATS],
    needs: Caps::PORTABLE,
    wg: 64,
    axis: (),
    grid: |p| tiger_grid_2d(p.rows),
  }
}

/// Shared explicit layouts and lazy pipeline caches for DBS-TIGER-DnR kernels.
pub(in crate::gpu) struct Tiger {
  pub(in crate::gpu) glob_ln: OpSlot<TigerGlobLnKernel>,
  pub(in crate::gpu) glob_ln_to_h: OpSlot<TigerGlobLnToHKernel>,
  pub(in crate::gpu) dw_conv_norm: OpSlot<TigerDwConvNormKernel>,
  pub(in crate::gpu) dw_conv_norm_h: OpSlot<TigerDwConvNormHKernel>,
  pub(in crate::gpu) dw_conv_norm_pair: OpSlot<TigerDwConvNormPairKernel>,
  pub(in crate::gpu) dw_conv_norm_pair_h: OpSlot<TigerDwConvNormPairHKernel>,
  pub(in crate::gpu) dw_conv_norm_ims_h: OpSlot<TigerDwConvNormImsHKernel>,
  pub(in crate::gpu) dw_conv_norm_ims_f32: OpSlot<TigerDwConvNormImsF32Kernel>,
  pub(in crate::gpu) avg_pool5_h: OpSlot<TigerAvgPool5HKernel>,
  pub(in crate::gpu) avg_pool_add_h: OpSlot<TigerAvgPoolAddHKernel>,
  pub(in crate::gpu) concat_transpose: OpSlot<TigerConcatTransposeKernel>,
  pub(in crate::gpu) add_pack_res: OpSlot<TigerAddPackResKernel>,
  pub(in crate::gpu) qkv_post: OpSlot<TigerQkvPostKernel>,
  pub(in crate::gpu) qkv_post_tiled: OpSlot<TigerQkvPostTiledKernel>,
  pub(in crate::gpu) softmax_rows: OpSlot<TigerSoftmaxRowsKernel>,
  pub(in crate::gpu) scatter_ctx: OpSlot<TigerScatterCtxKernel>,
  pub(in crate::gpu) out_proj_post: OpSlot<TigerOutProjPostKernel>,
  pub(in crate::gpu) ln_add_res_transpose: OpSlot<TigerLnAddResTransposeKernel>,
  pub(in crate::gpu) ln_add_res_inplace: OpSlot<TigerLnAddResInplaceKernel>,
  pub(in crate::gpu) ln_add_res_pack: OpSlot<TigerLnAddResPackKernel>,
}

impl Tiger {
  /// Allocates explicit layouts without compiling shaders; pipelines compile lazily on first use.
  pub(in crate::gpu) fn new(device: &wgpu::Device) -> Self {
    let qkv_post_abi = Abi::new(device);
    Self {
      glob_ln: OpSlot::new(device),
      glob_ln_to_h: OpSlot::new(device),
      dw_conv_norm: OpSlot::new(device),
      dw_conv_norm_h: OpSlot::new(device),
      dw_conv_norm_pair: OpSlot::new(device),
      dw_conv_norm_pair_h: OpSlot::new(device),
      dw_conv_norm_ims_h: OpSlot::new(device),
      dw_conv_norm_ims_f32: OpSlot::new(device),
      avg_pool5_h: OpSlot::new(device),
      avg_pool_add_h: OpSlot::new(device),
      concat_transpose: OpSlot::new(device),
      add_pack_res: OpSlot::new(device),
      qkv_post: OpSlot::with_abi(qkv_post_abi.clone()),
      qkv_post_tiled: OpSlot::with_abi(qkv_post_abi),
      softmax_rows: OpSlot::new(device),
      scatter_ctx: OpSlot::new(device),
      out_proj_post: OpSlot::new(device),
      ln_add_res_transpose: OpSlot::new(device),
      ln_add_res_inplace: OpSlot::new(device),
      ln_add_res_pack: OpSlot::new(device),
    }
  }
}
